/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/examples/models/muse-glimmer/runtime/engine/muse_glimmer_video_sampling.h>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/imgutils.h>
#include <libavutil/opt.h>
#include <libswscale/swscale.h>
}

#include <cstring>
#include <string_view>

namespace executorch::extension::llm {
namespace {
using runtime::Error;

uint32_t be32(std::string_view bytes, size_t offset) {
  const auto* p = reinterpret_cast<const uint8_t*>(bytes.data() + offset);
  return (uint32_t{p[0]} << 24) | (uint32_t{p[1]} << 16) |
      (uint32_t{p[2]} << 8) | p[3];
}

// Read only direct children, skipping media payloads by their box size.
std::string_view next_box(std::string_view& boxes, std::string_view type) {
  while (boxes.size() >= 8) {
    size_t header = 8;
    uint64_t size = be32(boxes, 0);
    if (size == 1 && boxes.size() >= 16) {
      header = 16;
      size = (uint64_t{be32(boxes, 8)} << 32) | be32(boxes, 12);
    } else if (size == 0) {
      size = boxes.size();
    }
    if (size < header || size > boxes.size()) {
      break;
    }
    auto box = boxes.substr(0, size);
    boxes.remove_prefix(size);
    if (box.substr(4, 4) == type) {
      return box.substr(header);
    }
  }
  return {};
}

// libavformat exposes aspect ratio but loses the absolute display size when
// the track scales both dimensions equally. tkhd dimensions are 16.16 values.
bool display_size(const std::vector<uint8_t>& bytes, int id, int& w, int& h) {
  std::string_view file(
      reinterpret_cast<const char*>(bytes.data()), bytes.size());
  auto movie = next_box(file, "moov");
  while (!movie.empty()) {
    auto track = next_box(movie, "trak");
    if (track.empty()) {
      break;
    }
    auto header = next_box(track, "tkhd");
    if (header.empty() || (header[0] != 0 && header[0] != 1)) {
      return false;
    }
    const bool v1 = header[0] == 1;
    const size_t offset = v1 ? 88 : 76;
    if (header.size() < offset + 8 ||
        be32(header, v1 ? 20 : 12) != static_cast<uint32_t>(id)) {
      continue;
    }
    w = be32(header, offset) >> 16;
    h = be32(header, offset + 4) >> 16;
    auto media = next_box(track, "mdia");
    auto info = next_box(media, "minf");
    auto data = next_box(info, "dinf");
    auto refs = next_box(data, "dref");
    // Only self-contained URL entries (flag 1, no location) are supported.
    if (refs.size() < 8 || !be32(refs, 4)) {
      return false;
    }
    const auto count = be32(refs, 4);
    refs.remove_prefix(8);
    for (uint32_t i = 0; i < count; ++i) {
      if (refs.size() < 12 || be32(refs, 0) != 12 ||
          refs.substr(4, 4) != "url " || be32(refs, 8) != 1) {
        return false;
      }
      refs.remove_prefix(12);
    }
    return refs.empty() && w > 0 && h > 0;
  }
  return false;
}

// Seek within the attachment, including MP4s with a trailing moov box.
struct Decoder {
  const std::vector<uint8_t>& bytes;
  const std::function<bool()>& cancelled;
  int64_t offset = 0;
  int packets = 0;
  int frames = 0;
  int64_t pixels_left = video::kMaxSourceDecodePixels;
  int64_t max_frame_pixels = 0;
  int max_dimension = 0;
  bool exhausted = false;

  // Charge actual allocations, including frames delayed or discarded by H.264.
  static int allocate_frame(AVCodecContext* ctx, AVFrame* frame, int flags) {
    auto& d = *static_cast<Decoder*>(ctx->opaque);
    const int64_t pixels = int64_t{frame->width} * frame->height;
    if (++d.frames > video::kMaxSourceFrames ||
        frame->width > d.max_dimension || frame->height > d.max_dimension ||
        pixels <= 0 || pixels > d.max_frame_pixels || pixels > d.pixels_left) {
      d.exhausted = true;
      return AVERROR(ENOMEM);
    }
    d.pixels_left -= pixels;
    return avcodec_default_get_buffer2(ctx, frame, flags);
  }

  AVFormatContext* format = avformat_alloc_context();
  AVIOContext* io = nullptr;
  AVCodecContext* codec = nullptr;
  AVPacket* packet = av_packet_alloc();
  AVFrame* frame = av_frame_alloc();
  uint8_t* pixels[4]{};
  int stride[4]{};
  SwsContext* scaler = nullptr;

  ~Decoder() {
    av_freep(&pixels[0]);
    sws_freeContext(scaler);
    av_frame_free(&frame);
    av_packet_free(&packet);
    avcodec_free_context(&codec);
    avformat_close_input(&format);
    if (io) {
      av_freep(&io->buffer);
      avio_context_free(&io);
    }
  }

  static int read(void* opaque, uint8_t* dst, int size) {
    auto& d = *static_cast<Decoder*>(opaque);
    const auto count = std::min<size_t>(size, d.bytes.size() - d.offset);
    if (!count) {
      return AVERROR_EOF;
    }
    std::memcpy(dst, d.bytes.data() + d.offset, count);
    d.offset += count;
    return static_cast<int>(count);
  }

  static int64_t seek(void* opaque, int64_t offset, int whence) {
    auto& d = *static_cast<Decoder*>(opaque);
    const int64_t size = d.bytes.size();
    if (whence == AVSEEK_SIZE) {
      return size;
    }
    if (whence != SEEK_SET || offset < 0 || offset > size) {
      return AVERROR(EINVAL);
    }
    d.offset = offset;
    return offset;
  }

  bool open() {
    constexpr int kBuffer = 32768;
    auto* buffer = static_cast<uint8_t*>(av_malloc(kBuffer));
    if (!buffer) {
      return false;
    }
    io = avio_alloc_context(buffer, kBuffer, 0, this, read, nullptr, seek);
    if (!io) {
      av_free(buffer);
      return false;
    }
    if (!format || !packet || !frame) {
      return false;
    }
    format->pb = io;
    format->interrupt_callback = {
        [](void* opaque) -> int {
          return static_cast<Decoder*>(opaque)->cancelled();
        },
        this};
    format->io_open =
        [](AVFormatContext*, AVIOContext**, const char*, int, AVDictionary**) {
          return AVERROR(EACCES);
        };
    const auto* mov = av_find_input_format("mov");
    AVDictionary* options = nullptr;
    av_dict_set(&options, "enable_drefs", "0", 0);
    av_dict_set(&options, "use_absolute_path", "0", 0);
    const bool ok =
        mov && avformat_open_input(&format, nullptr, mov, &options) == 0;
    av_dict_free(&options);
    return ok;
  }

  bool next(int stream) {
    int status;
    while ((status = avcodec_receive_frame(codec, frame)) == AVERROR(EAGAIN)) {
      do {
        av_packet_unref(packet);
        if (exhausted || cancelled()) {
          return false;
        }
        status = av_read_frame(format, packet);
        if (status >= 0 && ++packets > video::kMaxSourceFrames) {
          exhausted = true;
          return false;
        }
      } while (status >= 0 && packet->stream_index != stream);
      // Drain delayed B-frames at EOF.
      if ((status < 0 && status != AVERROR_EOF) ||
          avcodec_send_packet(codec, status < 0 ? nullptr : packet) < 0) {
        return false;
      }
    }
    return !exhausted && status == 0 && !(frame->flags & AV_FRAME_FLAG_CORRUPT);
  }
};

video::Rotation display_rotation(const AVStream* stream) {
  const auto* params = stream->codecpar;
  const auto* side = av_packet_side_data_get(
      params->coded_side_data,
      params->nb_coded_side_data,
      AV_PKT_DATA_DISPLAYMATRIX);
  const auto* data = side ? side->data : nullptr;
  const size_t size = side ? side->size : 0;
  if (!data) {
    return {1, 0, 0, 1};
  }
  int32_t matrix[9];
  if (size < sizeof(matrix)) {
    return {};
  }
  std::memcpy(matrix, data, sizeof(matrix));
  // Only unit-axis rotations and reflections are representable.
  for (int i : {0, 1, 3, 4}) {
    if (matrix[i] % 65536 != 0) {
      return {};
    }
  }
  return {
      matrix[0] / 65536,
      matrix[1] / 65536,
      matrix[3] / 65536,
      matrix[4] / 65536};
}
} // namespace

bool muse_glimmer_video_available() {
  return av_find_input_format("mov") && avcodec_find_decoder(AV_CODEC_ID_H264);
}

runtime::Result<std::vector<MuseGlimmerVideoPair>> decode_muse_glimmer_video(
    const std::vector<uint8_t>& bytes,
    MuseGlimmerImageLimits& limits,
    int64_t max_tokens_per_pair,
    int64_t max_source_frame_pixels,
    const std::function<bool()>& cancelled,
    MuseGlimmerVideoPixelRequirement* requirement) {
  if (bytes.size() < 12 || bytes.size() > limits.max_encoded_bytes ||
      std::memcmp(bytes.data() + 4, "ftyp", 4) != 0 || cancelled()) {
    return Error::InvalidExternalData;
  }
  Decoder d{bytes, cancelled};
  if (!d.open()) {
    return Error::InvalidExternalData;
  }
  const int index =
      av_find_best_stream(d.format, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
  if (index < 0) {
    return Error::InvalidExternalData;
  }
  auto* stream = d.format->streams[index];
  const auto* params = stream->codecpar;
  const int w = params->width;
  const int h = params->height;
  const auto rotation = display_rotation(stream);
  if (params->codec_id != AV_CODEC_ID_H264 || !rotation.valid() || w <= 0 ||
      h <= 0) {
    return Error::InvalidExternalData;
  }
  const auto source_frame_limit = video::source_frame_limit(w, h);
  const int indexed_samples = avformat_index_get_entries_count(stream);
  if (w > limits.max_image_dimension || h > limits.max_image_dimension ||
      int64_t(w) * h > max_source_frame_pixels ||
      stream->nb_frames > source_frame_limit ||
      indexed_samples > source_frame_limit) {
    return Error::OutOfResources;
  }
  int64_t frame_count = stream->nb_frames;
  if (frame_count > 0 && indexed_samples > 0) {
    // MOV edit lists can keep coded samples that the decoder consumes for
    // preroll without presenting them. Sample only the visible index entries.
    frame_count = 0;
    for (int i = 0; i < indexed_samples; ++i) {
      const auto* entry = avformat_index_get_entry(stream, i);
      frame_count += !(entry->flags & AVINDEX_DISCARD_FRAME);
    }
  }

  int display_w = 0;
  int display_h = 0;
  if (!display_size(bytes, stream->id, display_w, display_h)) {
    return Error::InvalidExternalData;
  }
  if (display_w > limits.max_image_dimension ||
      display_h > limits.max_image_dimension) {
    return Error::OutOfResources;
  }
  // A display size controls the grid. Crop only explicitly signalled borders.
  int left = 0, top = 0, clean_w = w, clean_h = h;
  if (const auto* crop = av_packet_side_data_get(
          params->coded_side_data,
          params->nb_coded_side_data,
          AV_PKT_DATA_FRAME_CROPPING)) {
    if (crop->size != 16) {
      return Error::InvalidExternalData;
    }
    const auto border = [&](int offset) {
      const auto* p = crop->data + offset;
      return p[0] | (uint32_t{p[1]} << 8) | (uint32_t{p[2]} << 16) |
          (uint32_t{p[3]} << 24);
    };
    if (int64_t{border(0)} + border(4) >= h ||
        int64_t{border(8)} + border(12) >= w) {
      return Error::InvalidExternalData;
    }
    top = border(0);
    left = border(8);
    clean_w -= left + border(12);
    clean_h -= top + border(4);
  }
  for (unsigned i = 0; i < d.format->nb_streams; ++i) {
    if (d.format->streams[i] != stream) {
      d.format->streams[i]->discard = AVDISCARD_ALL;
    }
  }
  const auto* decoder = avcodec_find_decoder(params->codec_id);
  d.codec = avcodec_alloc_context3(decoder);
  if (!decoder || !d.codec ||
      avcodec_parameters_to_context(d.codec, params) < 0) {
    return Error::InvalidExternalData;
  }
  d.max_frame_pixels = max_source_frame_pixels;
  d.max_dimension = limits.max_image_dimension;
  d.codec->opaque = &d;
  d.codec->get_buffer2 = Decoder::allocate_frame;
  if (av_opt_set_int(d.codec, "max_pixels", max_source_frame_pixels, 0) < 0 ||
      av_opt_set_int(d.codec, "threads", 1, 0) < 0 ||
      av_opt_set_int(d.codec, "err_detect", AV_EF_EXPLODE, 0) < 0 ||
      avcodec_open2(d.codec, decoder, nullptr) < 0) {
    return Error::InvalidExternalData;
  }

  return video::sample_pairs(
      rotation.a ? display_w : display_h,
      rotation.d ? display_h : display_w,
      frame_count,
      stream->duration * av_q2d(stream->time_base),
      max_tokens_per_pair,
      bytes.size(),
      limits,
      cancelled,
      [&](bool take, MuseGlimmerRGBImage& frame) {
        if (!d.next(index) || d.frame->width != w || d.frame->height != h) {
          return d.exhausted ? Error::OutOfResources
                             : Error::InvalidExternalData;
        }
        if (!take) {
          return Error::Ok;
        }
        d.scaler = sws_getCachedContext(
            d.scaler,
            w,
            h,
            static_cast<AVPixelFormat>(d.frame->format),
            w,
            h,
            AV_PIX_FMT_RGB24,
            SWS_BILINEAR,
            nullptr,
            nullptr,
            nullptr);
        // Match PyAV's RGB24 conversion, including row padding for swscale.
        if (!d.pixels[0] &&
            av_image_alloc(d.pixels, d.stride, w, h, AV_PIX_FMT_RGB24, 16) <
                0) {
          return Error::InvalidExternalData;
        }
        if (!d.scaler ||
            sws_scale(
                d.scaler,
                d.frame->data,
                d.frame->linesize,
                0,
                h,
                d.pixels,
                d.stride) != h) {
          return Error::InvalidExternalData;
        }
        frame.width = rotation.a ? clean_w : clean_h;
        frame.height = rotation.d ? clean_h : clean_w;
        frame.rgb = video::orient_rgb(
            video::PixelFormat::RGB24,
            d.pixels[0] + size_t(top) * d.stride[0] + 3 * left,
            d.stride[0],
            clean_w,
            clean_h,
            rotation,
            frame.width,
            frame.height);
        return Error::Ok;
      },
      requirement);
}
} // namespace executorch::extension::llm
