// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <executorch/backends/native/runtime/deserialize/Package.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <limits>
#include <stdexcept>
#include <string_view>

#include <executorch/backends/native/runtime/deserialize/DeserializeError.h>
#include <executorch/backends/native/runtime/deserialize/Json.h>
#include <executorch/backends/native/runtime/deserialize/Limits.h>

namespace ptn {
namespace {

// Reserved by safetensors, so it can never name a constant.
constexpr std::string_view kMetadataKey = "__metadata__";
std::atomic<uint64_t> next_package_id{1};

std::unordered_map<std::string, std::string> parse_aliases(
    ByteSpan member,
    const SafeTensorsReader& tensors) {
  Json doc;
  try {
    doc = parse_json(std::string_view(
        reinterpret_cast<const char*>(member.data()), member.size()));
  } catch (const Json::exception& error) {
    throw std::runtime_error(
        "package: invalid aliases.json: " + std::string(error.what()));
  }
  if (!doc.is_object()) {
    throw std::runtime_error("package: aliases.json is not a JSON object");
  }
  if (doc.size() > detail::kMaxAliasCount) {
    throw ResourceLimitError("package: alias count exceeds limit");
  }

  std::unordered_map<std::string, std::string> aliases;
  for (auto entry = doc.begin(); entry != doc.end(); ++entry) {
    const std::string& key = entry.key();
    if (!entry.value().is_string()) {
      throw std::runtime_error(
          "package: alias '" + key + "' does not name a string owner");
    }
    const std::string& owner = entry.value().get_ref<const std::string&>();
    if (key == kMetadataKey) {
      throw std::runtime_error(
          "package: alias key is reserved by safetensors: " + key);
    }
    if (key.starts_with(SafeTensorsReader::kPaddingPrefix)) {
      throw std::runtime_error("package: alias key names padding: " + key);
    }
    // An owner is always a real safetensors entry and an alias is never one, so
    // resolution stays a single lookup. Enforce both rather than trusting it.
    if (tensors.find(owner) == nullptr) {
      std::string message = "package: alias '";
      message += key;
      message += "' names owner '";
      message += owner;
      message += "', which has no safetensors entry";
      throw std::runtime_error(message);
    }
    if (tensors.find(key) != nullptr) {
      throw std::runtime_error(
          "package: '" + key + "' is both a safetensors owner and an alias");
    }
    aliases.emplace(key, owner);
  }
  return aliases;
}

Json parse_metadata(std::string_view text) {
  Json doc;
  try {
    doc = parse_json(text);
  } catch (const Json::exception& error) {
    throw std::runtime_error(
        "package: invalid metadata.json: " + std::string(error.what()));
  }
  if (!doc.is_object()) {
    throw std::runtime_error("package: metadata.json is not a JSON object");
  }
  for (auto entry = doc.begin(); entry != doc.end(); ++entry) {
    const Json& value = entry.value();
    const auto scalar = [](const Json& v) {
      return v.is_boolean() || v.is_number() || v.is_string();
    };
    if (entry.key().empty() ||
        !(scalar(value) ||
          (value.is_array() &&
           std::all_of(value.begin(), value.end(), scalar)))) {
      throw std::runtime_error(
          "package: metadata '" + entry.key() +
          "' must be a JSON scalar or a list of scalars");
    }
  }
  return doc;
}

// nlohmann parses an integer past int64_t's range as unsigned.
bool is_metadata_int(const Json& value) {
  return value.is_number_integer() &&
      (!value.is_number_unsigned() ||
       value.get<uint64_t>() <=
           static_cast<uint64_t>(std::numeric_limits<int64_t>::max()));
}

// The imports metadata lists, one `import.<data key>` name per import whose
// value names the base constant; base names may repeat.
std::vector<ConstantImport> parse_imports(
    const Json& doc,
    const Package& package) {
  std::vector<ConstantImport> imports;
  for (auto entry = doc.begin(); entry != doc.end(); ++entry) {
    const std::string& name = entry.key();
    if (!name.starts_with(kImportMetadataPrefix)) {
      continue;
    }
    std::string key = name.substr(kImportMetadataPrefix.size());
    if (key.empty() || !entry.value().is_string() ||
        entry.value().get_ref<const std::string&>().empty()) {
      throw std::runtime_error(
          "package: metadata '" + name +
          "' must import a key from a non-empty base name");
    }
    if (key == kMetadataKey ||
        key.starts_with(SafeTensorsReader::kPaddingPrefix)) {
      throw std::runtime_error(
          "package: imported key '" + key + "' is reserved by PTN");
    }
    if (package.constant_info(key)) {
      throw std::runtime_error(
          "package: '" + key + "' is both imported and stored");
    }
    imports.push_back(
        {std::move(key), entry.value().get_ref<const std::string&>()});
  }
  return imports;
}

} // namespace

void check_little_endian_host(std::endian host) {
  if (host != std::endian::little) {
    throw std::runtime_error(
        "package: PTN data is little-endian; big-endian hosts are not "
        "supported yet");
  }
}

bool Package::looks_like_package(ByteSpan bytes) {
  // Every zip record signature begins "PK"; a bare .ptg starts with a
  // flatbuffer root offset followed by "NPTG" at offset 4, so this cannot
  // collide.
  return bytes.size() >= 2 && bytes[0] == 'P' && bytes[1] == 'K';
}

Package::Package()
    : id_(next_package_id.fetch_add(1, std::memory_order_relaxed)) {}

Package Package::load(OwnedBytes bytes) {
  check_little_endian_host();
  Package out;
  out.archive_bytes_ = std::make_shared<const OwnedBytes>(std::move(bytes));
  if (out.archive_bytes_->span().size() > detail::kMaxPackageBytes) {
    throw ResourceLimitError("package: image exceeds size limit");
  }
  out.zip_ = ZipReader::open(out.archive_bytes_->span());
  out.load_metadata();
  return out;
}

Package Package::load(const std::string& path) {
  check_little_endian_host();
  std::optional<OwnedBytes> mapped;
  try {
    mapped = OwnedBytes::from_file(path, true, detail::kMaxPackageBytes);
  } catch (const ResourceLimitError&) {
    throw;
  } catch (const std::runtime_error&) {
    // No mmap on this platform or filesystem. Opening through libzip reports
    // any error that is not about mapping.
  }
  if (mapped) {
    return load(std::move(*mapped));
  }
  Package out;
  out.zip_ = ZipReader::open(path);
  out.load_metadata();
  return out;
}

Package& Package::operator=(Package&& other) noexcept {
  if (this != &other) {
    zip_.reset();
    id_ = other.id_;
    archive_bytes_ = std::move(other.archive_bytes_);
    zip_ = std::move(other.zip_);
    program_ = std::move(other.program_);
    tensors_ = std::move(other.tensors_);
    tensor_data_offset_ = other.tensor_data_offset_;
    aliases_ = std::move(other.aliases_);
    metadata_ = std::move(other.metadata_);
    annotations_ = std::move(other.annotations_);
    annotations_size_ = other.annotations_size_;
    imports_ = std::move(other.imports_);
    import_index_ = std::move(other.import_index_);
    bound_imports_ = std::move(other.bound_imports_);
  }
  return *this;
}

void Package::load_metadata() {
  const std::optional<size_t> program_size = zip_->member_size(kProgramEntry);
  if (!program_size) {
    throw std::runtime_error(
        std::string("package: missing required member ") + kProgramEntry);
  }
  if (*program_size > detail::kMaxProgramBytes) {
    throw ResourceLimitError("package: program exceeds size limit");
  }
  program_ = zip_->read(kProgramEntry);

  // Absent whenever the program references no constants, which is normal for a
  // graph over user inputs alone.
  const std::optional<size_t> tensor_size =
      zip_->member_size(kSafeTensorsEntry);
  if (tensor_size) {
    std::array<uint8_t, SafeTensorsReader::kLengthPrefixSize> prefix{};
    if (*tensor_size < prefix.size()) {
      throw std::runtime_error(
          "package: safetensors member is shorter than its length prefix");
    }
    zip_->read_into(kSafeTensorsEntry, 0, MutableByteSpan(prefix));
    const size_t header_size = SafeTensorsReader::header_size(prefix);
    if (header_size > detail::kMaxJsonBytes) {
      throw ResourceLimitError(
          "package: safetensors header exceeds size limit");
    }
    if (header_size > *tensor_size - prefix.size()) {
      throw std::runtime_error(
          "package: safetensors header exceeds its zip member");
    }
    std::vector<uint8_t> header(header_size);
    zip_->read_into(kSafeTensorsEntry, prefix.size(), MutableByteSpan(header));
    tensor_data_offset_ = prefix.size() + header_size;
    tensors_ = SafeTensorsReader::open_header(
        ByteSpan(header), *tensor_size - tensor_data_offset_);
  }

  const std::optional<size_t> aliases_size = zip_->member_size(kAliasesEntry);
  if (aliases_size) {
    if (!tensors_) {
      throw std::runtime_error(
          std::string("package: has ") + kAliasesEntry + " but no " +
          kSafeTensorsEntry);
    }
    if (*aliases_size > detail::kMaxJsonBytes) {
      throw ResourceLimitError("package: aliases exceed size limit");
    }
    const std::vector<uint8_t> aliases = zip_->read(kAliasesEntry);
    aliases_ = parse_aliases(ByteSpan(aliases), *tensors_);
  }

  const std::optional<size_t> metadata_size = zip_->member_size(kMetadataEntry);
  if (metadata_size) {
    if (*metadata_size > detail::kMaxJsonBytes) {
      throw ResourceLimitError("package: metadata exceeds size limit");
    }
    const std::vector<uint8_t> metadata = zip_->read(kMetadataEntry);
    metadata_.assign(metadata.begin(), metadata.end());
    imports_ = parse_imports(parse_metadata(metadata_), *this);
    for (size_t i = 0; i < imports_.size(); ++i) {
      import_index_.emplace(imports_[i].data_key, i);
    }
  }

  annotations_size_ = zip_->member_size(kAnnotationsEntry);
  if (annotations_size_ && *annotations_size_ <= detail::kMaxJsonBytes) {
    const std::vector<uint8_t> annotations = zip_->read(kAnnotationsEntry);
    annotations_.assign(annotations.begin(), annotations.end());
  }
}

std::optional<int64_t> Package::metadata_int(const std::string& name) const {
  if (metadata_.empty()) {
    return std::nullopt;
  }
  const Json doc = parse_metadata(metadata_);
  const auto found = doc.find(name);
  if (found == doc.end()) {
    return std::nullopt;
  }
  if (!is_metadata_int(*found)) {
    throw std::runtime_error(
        "package: metadata '" + name + "' is not an integer");
  }
  return found->get<int64_t>();
}

std::optional<std::vector<int64_t>> Package::metadata_ints(
    const std::string& name) const {
  if (metadata_.empty()) {
    return std::nullopt;
  }
  const Json doc = parse_metadata(metadata_);
  const auto found = doc.find(name);
  if (found == doc.end()) {
    return std::nullopt;
  }
  if (!found->is_array() ||
      !std::all_of(found->begin(), found->end(), is_metadata_int)) {
    throw std::runtime_error(
        "package: metadata '" + name + "' is not a list of integers");
  }
  return found->get<std::vector<int64_t>>();
}

std::optional<std::string> Package::metadata_string(
    const std::string& name) const {
  if (metadata_.empty()) {
    return std::nullopt;
  }
  const Json doc = parse_metadata(metadata_);
  const auto found = doc.find(name);
  if (found == doc.end()) {
    return std::nullopt;
  }
  if (!found->is_string()) {
    throw std::runtime_error(
        "package: metadata '" + name + "' is not a string");
  }
  return found->get<std::string>();
}

std::optional<std::vector<std::string>> Package::metadata_strings(
    const std::string& name) const {
  if (metadata_.empty()) {
    return std::nullopt;
  }
  const Json doc = parse_metadata(metadata_);
  const auto found = doc.find(name);
  if (found == doc.end()) {
    return std::nullopt;
  }
  if (!found->is_array() ||
      !std::all_of(found->begin(), found->end(), [](const Json& item) {
        return item.is_string();
      })) {
    throw std::runtime_error(
        "package: metadata '" + name + "' is not a list of strings");
  }
  return found->get<std::vector<std::string>>();
}

std::optional<bool> Package::metadata_bool(const std::string& name) const {
  if (metadata_.empty()) {
    return std::nullopt;
  }
  const Json doc = parse_metadata(metadata_);
  const auto found = doc.find(name);
  if (found == doc.end()) {
    return std::nullopt;
  }
  if (!found->is_boolean()) {
    throw std::runtime_error(
        "package: metadata '" + name + "' is not a boolean");
  }
  return found->get<bool>();
}

std::optional<double> Package::metadata_double(const std::string& name) const {
  if (metadata_.empty()) {
    return std::nullopt;
  }
  const Json doc = parse_metadata(metadata_);
  const auto found = doc.find(name);
  if (found == doc.end()) {
    return std::nullopt;
  }
  if (!found->is_number()) {
    throw std::runtime_error(
        "package: metadata '" + name + "' is not a number");
  }
  return found->get<double>();
}

const Package::BoundImport* Package::bound_import(
    const std::string& key) const {
  const auto found = bound_imports_.find(key);
  return found == bound_imports_.end() ? nullptr : &found->second;
}

const ConstantImport* Package::find_import(const std::string& key) const {
  const auto found = import_index_.find(key);
  return found == import_index_.end() ? nullptr : &imports_[found->second];
}

std::optional<Package::ImportSource> Package::import_source(
    const std::string& key) const {
  const BoundImport* bound = bound_import(key);
  if (bound == nullptr) {
    return std::nullopt;
  }
  return ImportSource{bound->base.get(), bound->key};
}

void Package::bind_import(
    const std::string& key,
    std::shared_ptr<const Package> base,
    const std::string& base_key) {
  const std::string what = "package: cannot bind import '" + key + "': ";
  if (find_import(key) == nullptr) {
    throw std::invalid_argument(what + "it is not an import");
  }
  if (bound_imports_.contains(key)) {
    throw std::invalid_argument(what + "it is already bound");
  }
  if (base == nullptr || base.get() == this) {
    throw std::invalid_argument(what + "it needs another package as its base");
  }
  if (base->find_import(base_key) != nullptr) {
    throw std::invalid_argument(
        what + "the base imports '" + base_key + "' too");
  }
  if (!base->constant_info(base_key)) {
    throw std::invalid_argument(
        what + "the base has no constant '" + base_key + "'");
  }
  bound_imports_.emplace(key, BoundImport{std::move(base), base_key});
}

std::optional<ConstantInfo> Package::constant_info(
    const std::string& key) const {
  if (const BoundImport* bound = bound_import(key)) {
    std::optional<ConstantInfo> out = bound->base->constant_info(bound->key);
    if (!out) {
      throw std::logic_error(
          "package: imported '" + key + "' lost its base constant '" +
          bound->key + "'");
    }
    out->owner = key;
    return out;
  }
  if (!tensors_) {
    return std::nullopt;
  }
  const auto alias = aliases_.find(key);
  const std::string& owner = alias == aliases_.end() ? key : alias->second;

  const TensorEntry* entry = tensors_->find(owner);
  if (entry == nullptr) {
    return std::nullopt;
  }

  ConstantInfo out;
  out.package_id = id_;
  out.dtype = entry->dtype;
  out.sizes = &entry->sizes;
  out.nbytes = entry->nbytes;
  out.owner = owner;
  return out;
}

std::optional<OwnedBytes> Package::acquire_constant(
    const std::string& key) const {
  const std::optional<ConstantInfo> info = constant_info(key);
  if (!info) {
    return std::nullopt;
  }
  std::vector<uint8_t> bytes(info->nbytes);
  load_constant_into(key, MutableByteSpan(bytes));
  return OwnedBytes::from_vector(std::move(bytes));
}

std::optional<OwnedBytes> Package::view_constant(const std::string& key) const {
  if (const BoundImport* bound = bound_import(key)) {
    return bound->base->view_constant(bound->key);
  }
  const std::optional<ConstantInfo> info = constant_info(key);
  if (!info) {
    return std::nullopt;
  }
  const std::optional<ByteSpan> member = zip_->member_bytes(kSafeTensorsEntry);
  if (!member) {
    return std::nullopt;
  }
  return OwnedBytes::view(
      archive_bytes_,
      member->subspan(
          tensor_data_offset_ + tensors_->find(info->owner)->offset,
          info->nbytes));
}

bool Package::load_constant_into(
    const std::string& key,
    MutableByteSpan destination) const {
  if (const BoundImport* bound = bound_import(key)) {
    return bound->base->load_constant_into(bound->key, destination);
  }
  const std::optional<ConstantInfo> info = constant_info(key);
  if (!info) {
    return false;
  }
  if (destination.size() != info->nbytes) {
    throw std::runtime_error(
        "package: destination for '" + key + "' has " +
        std::to_string(destination.size()) + " bytes; expected " +
        std::to_string(info->nbytes));
  }
  const TensorEntry* entry = tensors_->find(info->owner);
  zip_->read_into(
      kSafeTensorsEntry, tensor_data_offset_ + entry->offset, destination);
  return true;
}

void Package::verify() const {
  zip_->verify(kProgramEntry);
  if (tensors_) {
    zip_->verify(kSafeTensorsEntry);
  }
  for (const char* member :
       {kAliasesEntry, kMetadataEntry, kAnnotationsEntry}) {
    if (zip_->member_size(member)) {
      zip_->verify(member);
    }
  }
}

std::vector<std::string> Package::keys() const {
  std::vector<std::string> out;
  if (tensors_) {
    out = tensors_->names();
  }
  for (const auto& alias : aliases_) {
    out.push_back(alias.first);
  }
  for (const auto& bound : bound_imports_) {
    out.push_back(bound.first);
  }
  std::ranges::sort(out);
  return out;
}

const std::vector<std::string>& Package::owner_keys() const {
  static const std::vector<std::string> kNone;
  return tensors_ ? tensors_->names() : kNone;
}

size_t Package::constant_bytes() const {
  return tensors_ ? tensors_->total_bytes() : 0;
}

} // namespace ptn
