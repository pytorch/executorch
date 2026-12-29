load("@fbcode_macros//build_defs:build_file_migration.bzl", "non_fbcode_target")
load("@fbsource//tools/build_defs:fb_native_wrapper.bzl", "fb_native")

def export_kotlin_sources(srcs):
    for src in srcs:
        non_fbcode_target(
            _kind = fb_native.export_file,
            name = src,
            src = src,
            visibility = ["PUBLIC"],
        )
