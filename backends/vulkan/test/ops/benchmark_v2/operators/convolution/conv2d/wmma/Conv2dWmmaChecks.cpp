// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <executorch/backends/vulkan/runtime/graph/ops/impl/convolution/conv2d/wmma/Conv2dWmmaFamily.h>
#include <executorch/backends/vulkan/runtime/graph/ops/impl/gemm/linear/qw/wmma/WmmaLinear.h>
#include <executorch/backends/vulkan/test/ops/benchmark_v2/framework/CaseCheckRegistry.h>
#include <executorch/backends/vulkan/test/ops/benchmark_v2/framework/Config.h>
#include <executorch/backends/vulkan/test/ops/benchmark_v2/framework/OperatorBenchmark.h>
#include <executorch/backends/vulkan/test/ops/benchmark_v2/framework/Reference.h>
#include <executorch/backends/vulkan/test/ops/benchmark_v2/framework/Validation.h>

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace vkcompute::shader_profiling {

namespace {

bool is_wmma_kernel(const std::string& kernel) {
  return kernel.rfind("conv2d_wmma_", 0) == 0;
}

// An operator case built on its route in a graph of its own, whose tensors
// are created with the declared sizes and, where `built_sizes` names them,
// resized to those before the operator is built.
struct RoutedGraph {
  ComputeGraph graph;
  std::map<std::string, ValueRef> tensors;
  std::vector<std::string> kernels;
  bool wmma = false;

  RoutedGraph(
      const Json& spec,
      const TensorData& host_data,
      const Json& built_sizes = Json::object())
      : graph(force_resize_config()) {
    tensors = create_tensors(spec, graph, host_data, true);
    for (const auto& item : built_sizes.items()) {
      graph.virtual_resize(
          tensors.at(item.key()), item.value().get<std::vector<int64_t>>());
    }
    const std::vector<ValueRef> args =
        build_operator_args(spec, graph, tensors);
    build_operator_route(spec, graph, args);
    for (const auto& node : graph.execute_nodes()) {
      kernels.push_back(node->name());
      wmma = wmma || is_wmma_kernel(node->name());
    }
  }

  static GraphConfig force_resize_config() {
    GraphConfig config;
    config.force_resize = true;
    return config;
  }
};

// Runs each case of `cases` that its device routes to a conv2d_wmma kernel;
// the others are listed in `not_run`. Skips the check if none runs.
template <typename Fn>
void for_each_wmma_case(
    const std::vector<Json>& cases,
    const TensorData& host_data,
    const Json& built_sizes,
    Json& not_run,
    const Fn& fn) {
  size_t run = 0;
  for (const Json& spec : cases) {
    reference::require(
        spec.at("tensors") == cases.front().at("tensors") &&
            spec.at("args") == cases.front().at("args"),
        "operator_case may sweep its route only");
    const Json route = spec.value("route", Json("auto"));
    try {
      RoutedGraph routed(spec, host_data, built_sizes);
      if (!routed.wmma) {
        not_run.push_back(
            {{"route", route},
             {"reason", "Not routed to a conv2d_wmma kernel"},
             {"kernels", routed.kernels}});
        continue;
      }
      fn(routed, route);
      ++run;
    } catch (const UnsupportedRoute& error) {
      not_run.push_back({{"route", route}, {"reason", error.what()}});
    } catch (const vkapi::ShaderNotSupportedError& error) {
      not_run.push_back({{"route", route}, {"reason", error.what()}});
    }
  }
  if (run == 0) {
    throw UnsupportedRoute(
        "No case runs a conv2d_wmma kernel on this device: " + not_run.dump());
  }
}

std::vector<float> execute(
    RoutedGraph& routed,
    const Json& spec,
    const TensorData& host_data,
    const std::string& output_name) {
  ComputeGraph& graph = routed.graph;
  const ValueRef staging =
      graph.set_output_tensor(routed.tensors.at(output_name), vkapi::kFloat);
  graph.prepare();
  graph.prepack();
  graph.propagate_resize();
  copy_validation_inputs(spec, graph, routed.tensors, host_data);
  graph.execute();
  std::vector<float> output(
      tensor_numel(spec.at("tensors").at(output_name).at("sizes")));
  graph.maybe_cast_and_copy_from_staging(
      staging, output.data(), output.size(), vkapi::kFloat);
  return output;
}

// The conv2d_wmma kernels compute what another route of the same convolution
// computes, value for value: `parameters.operator_case` expands to cases that
// differ in their route only, and the output of each one that runs a
// conv2d_wmma kernel on this device must equal the output of the same case on
// `parameters.expected_route`. For data on which the expected route is exact up
// to its f16 rounding points, which the benchmark's reference does not model.
// Counted separately and not mismatches: a zero of the other sign, and two
// values that are both below the smallest normal f16 in magnitude (a device
// may flush those to zero, or return a sum that cancels exactly as a few
// 2^-24).
Json check_conv2d_wmma_matches_route(const Json& spec, ComputeGraph&) {
  const Json& parameters = spec.at("parameters");
  const std::vector<Json> cases = parse_configs(parameters.at("operator_case"));
  reference::require(!cases.empty(), "operator_case expands to no case");
  const std::string output_name = parameters.at("output_name");
  const TensorData host_data = prepare_tensor_data(cases.front());

  Json expected_spec = cases.front();
  expected_spec["route"] = parameters.at("expected_route");
  RoutedGraph expected_graph(expected_spec, host_data);
  reference::require(
      !expected_graph.wmma,
      "The expected route runs a conv2d_wmma kernel: " +
          Json(expected_graph.kernels).dump());
  const std::vector<float> expected =
      execute(expected_graph, expected_spec, host_data, output_name);

  Json compared = Json::array();
  Json not_run = Json::array();
  bool pass = true;
  for_each_wmma_case(
      cases,
      host_data,
      Json::object(),
      not_run,
      [&](RoutedGraph& routed, const Json& route) {
        const std::vector<float> actual =
            execute(routed, cases.front(), host_data, output_name);
        size_t mismatches = 0;
        size_t zero_signs = 0;
        size_t below_normal = 0;
        const float min_normal_f16 = 6.103515625e-5f;
        Json first_mismatches = Json::array();
        for (size_t i = 0; i < expected.size(); ++i) {
          if (std::fabs(actual[i]) < min_normal_f16 &&
              std::fabs(expected[i]) < min_normal_f16) {
            if (actual[i] != expected[i]) {
              ++below_normal;
            } else if (
                std::memcmp(&actual[i], &expected[i], sizeof(float)) != 0) {
              ++zero_signs;
            }
          } else if (!(actual[i] == expected[i])) {
            if (mismatches++ < 8) {
              first_mismatches.push_back(
                  {{"index", i},
                   {"expected", expected[i]},
                   {"actual", actual[i]}});
            }
          }
        }
        pass = pass && mismatches == 0;
        compared.push_back(
            {{"route", route},
             {"kernels", routed.kernels},
             {"mismatch_count", mismatches},
             {"zero_sign_differences", zero_signs},
             {"below_normal_f16_differences", below_normal},
             {"first_mismatches", first_mismatches}});
      });
  return {
      {"status", pass ? "PASS" : "FAIL"},
      {"expected_route", parameters.at("expected_route")},
      {"expected_kernels", expected_graph.kernels},
      {"element_count", expected.size()},
      {"compared", compared},
      {"not_run", not_run}};
}

// A conv2d_wmma node computes one batch of a fixed number of input channels,
// and must reject a resize that leaves either rather than write part of the
// output. `parameters.operator_case` declares its tensors with the sizes of
// their allocation and expands to cases that differ in their route only;
// `parameters.built_sizes` are the sizes the operator is built with, and each
// entry of `parameters.rejected_sizes` resizes inputs to sizes whose
// propagation must fail.
Json check_conv2d_wmma_resize_guard(const Json& spec, ComputeGraph&) {
  const Json& parameters = spec.at("parameters");
  const std::vector<Json> cases = parse_configs(parameters.at("operator_case"));
  reference::require(!cases.empty(), "operator_case expands to no case");
  const TensorData host_data = prepare_tensor_data(cases.front());

  Json results = Json::array();
  Json not_run = Json::array();
  bool pass = true;
  for (const Json& rejected_sizes : parameters.at("rejected_sizes")) {
    for_each_wmma_case(
        cases,
        host_data,
        parameters.at("built_sizes"),
        not_run,
        [&](RoutedGraph& routed, const Json& route) {
          ComputeGraph& graph = routed.graph;
          graph.prepare();
          graph.prepack();
          graph.propagate_resize();
          for (const auto& item : rejected_sizes.items()) {
            const ValueRef ref = routed.tensors.at(item.key());
            bool found = false;
            for (size_t i = 0; i < graph.inputs().size(); ++i) {
              if (graph.inputs().at(i).value == ref) {
                graph.resize_input(i, item.value().get<std::vector<int64_t>>());
                found = true;
              }
            }
            reference::require(found, "Resized tensor is not a staged input");
          }
          Json error = nullptr;
          try {
            graph.propagate_resize();
          } catch (const vkapi::Error& e) {
            error = e.what();
          }
          pass = pass && !error.is_null();
          results.push_back(
              {{"route", route},
               {"kernels", routed.kernels},
               {"sizes", rejected_sizes},
               {"rejected", !error.is_null()},
               {"error", error}});
        });
  }
  return {
      {"status", pass ? "PASS" : "FAIL"},
      {"resizes", results},
      {"not_run", not_run}};
}

// operator_dynamic_resize, plus the kernel the convolution is built with on
// this device (a conv2d node keeps it across resizes, so no shader profiling
// record is needed). `parameters.expected_kernels` maps the name of a conv2d
// family (Conv2dWmmaFamily.h; "none" for a device that matches no family) to
// the prefix of that kernel. Without an entry for its family the device must
// build no conv2d_wmma kernel, and with one, no conv2d_wmma kernel but the
// expected one.
//
// ETVK_WMMA_EXPECTED_FAMILY, as for the wmma_family_route check of the linear
// families, states what the run expects of the device instead of taking it
// from the selector under test: with amd, xe2, nvidia or none the device must
// match that family, with software it must match none, and in both a case
// that does not run (unsupported shader or route) fails instead of reporting
// SKIP.
Json check_conv2d_wmma_family_route(const Json& spec, ComputeGraph& graph) {
  const char* env = std::getenv("ETVK_WMMA_EXPECTED_FAMILY");
  std::string expected_family = env == nullptr ? "" : env;
  if (expected_family == "software") {
    expected_family = "none";
  }
  reference::require(
      expected_family.empty() || expected_family == "amd" ||
          expected_family == "xe2" || expected_family == "nvidia" ||
          expected_family == "none",
      "ETVK_WMMA_EXPECTED_FAMILY must be amd, xe2, nvidia, none or software, "
      "not " +
          expected_family);
  const std::string family =
      conv2d_wmma_family_name(conv2d_wmma_family(coopmat_device_key(&graph)));
  reference::require(
      expected_family.empty() || family == expected_family,
      "Device matches conv2d family " + family +
          "; ETVK_WMMA_EXPECTED_FAMILY expects " + expected_family);

  const Json& expected_kernels = spec.at("parameters").at("expected_kernels");
  const Json expected =
      expected_kernels.contains(family) ? expected_kernels.at(family) : Json();
  const auto check_step = [&](const Json&, ComputeGraph& step_graph) {
    Json kernels = Json::array();
    bool found = false;
    for (const auto& node : step_graph.execute_nodes()) {
      const std::string& kernel = node->name();
      kernels.push_back(kernel);
      const bool is_expected = expected.is_string() &&
          kernel.rfind(expected.get<std::string>(), 0) == 0;
      found = found || is_expected;
      reference::require(
          is_expected || !is_wmma_kernel(kernel),
          "Family " + family + " built " + kernel + "; expected " +
              (expected.is_string() ? expected.dump()
                                    : "no conv2d_wmma kernel"));
    }
    reference::require(
        !expected.is_string() || found,
        "Family " + family + " did not build " + expected.dump() +
            "; built: " + kernels.dump());
    return kernels;
  };
  Json result;
  try {
    result = validate_operator_dynamic_resize(spec, graph, check_step);
  } catch (const vkapi::ShaderNotSupportedError& error) {
    if (expected_family.empty()) {
      throw;
    }
    throw std::runtime_error(
        std::string("Required case did not run: ") + error.what());
  } catch (const UnsupportedRoute& error) {
    if (expected_family.empty()) {
      throw;
    }
    throw std::runtime_error(
        std::string("Required case did not run: ") + error.what());
  }
  result["family"] = family;
  result["expected_family"] =
      expected_family.empty() ? Json(nullptr) : Json(expected_family);
  result["expected_kernel"] = expected;
  return result;
}

REGISTER_CASE_CHECKS {
  REGISTER_CASE_CHECK(conv2d_wmma_family_route, check_conv2d_wmma_family_route);
  REGISTER_CASE_CHECK(
      conv2d_wmma_matches_route, check_conv2d_wmma_matches_route);
  REGISTER_CASE_CHECK(conv2d_wmma_resize_guard, check_conv2d_wmma_resize_guard);
}

} // namespace

} // namespace vkcompute::shader_profiling
