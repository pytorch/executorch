# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

#
# This file is intended to have helper functions to keep the CMakeLists.txt
# concise. If there are any helper function can be re-used, it's recommented to
# add them here.
#
# ### Editing this file ###
#
# This file should be formatted with
# ~~~
# cmake-format -i Utils.cmake
# ~~~
# It should also be cmake-lint clean.
#

# Set ccache variables if the program exists.
function(executorch_try_enabling_ccache)
  find_program(CCACHE_PROGRAM ccache)
  if(CCACHE_PROGRAM)
    set(CMAKE_CXX_COMPILER_LAUNCHER
        "${CCACHE_PROGRAM}"
        PARENT_SCOPE
    )
    set(CMAKE_C_COMPILER_LAUNCHER
        "${CCACHE_PROGRAM}"
        PARENT_SCOPE
    )
    set(CCACHE_PROGRAM
        "${CCACHE_PROGRAM}"
        PARENT_SCOPE
    )
    message(STATUS "ccache found and enabled for faster builds")
  else()
    set(CCACHE_PROGRAM
        "CCACHE_PROGRAM-NOTFOUND"
        PARENT_SCOPE
    )
    message(STATUS "ccache not found, builds will not be cached")
  endif()
endfunction()

# This is the funtion to use -Wl, --whole-archive to link static library NB:
# target_link_options is broken for this case, it only append the interface link
# options of the first library.
function(executorch_kernel_link_options target_name)
  # target_link_options(${target_name} INTERFACE
  # "$<LINK_LIBRARY:WHOLE_ARCHIVE,target_name>")
  target_link_options(
    ${target_name} INTERFACE "SHELL:LINKER:--whole-archive \
    $<TARGET_FILE:${target_name}> \
    LINKER:--no-whole-archive"
  )
endfunction()

# Same as executorch_kernel_link_options but it's for MacOS linker
function(executorch_macos_kernel_link_options target_name)
  target_link_options(
    ${target_name} INTERFACE
    "SHELL:LINKER:-force_load,$<TARGET_FILE:${target_name}>"
  )
endfunction()

# Same as executorch_kernel_link_options but it's for MSVC linker
function(executorch_msvc_kernel_link_options target_name)
  target_link_options(
    ${target_name} INTERFACE
    "SHELL:LINKER:/WHOLEARCHIVE:$<TARGET_FILE:${target_name}>"
  )
endfunction()

# Bundle a static library's whole contents into a target.
#
# Deliberately a link option rather than the WHOLE_ARCHIVE link feature: that
# feature refuses to coexist with the plain references other targets make to the
# same archive, which the archives bundled here all have, until CMake 3.30. Link
# options are also emitted before the ordered link libraries, which keeps a
# bundled archive ahead of anything that would otherwise satisfy the same
# symbols.
#
# EXPORTED says the archive's symbols are part of what the target exports. On
# Windows that bundles the archive as objects, because the export list
# WINDOWS_EXPORT_ALL_SYMBOLS builds covers only the target's own objects;
# without it the archive is bundled with /WHOLEARCHIVE and stays private to the
# DLL. Stated by the caller rather than inferred from that property, so the
# result does not depend on the order of calls. Ignored elsewhere, where the
# whole archive is exported either way.
function(executorch_target_whole_archive target_name archive_target)
  cmake_parse_arguments(ARG "EXPORTED" "" "" ${ARGN})
  # One self-contained option per archive. The path sits inside the option so
  # its text is unique, which matters because CMake removes a duplicate option
  # and that would leave every archive after the first outside the scope,
  # silently dropping its registration objects.
  #
  # The cost, measured rather than assumed: CMake splits a comma-joined LINKER:
  # list at every comma, so an archive whose path contains one reaches the
  # linker as two broken arguments and the link fails. Accepted, because the
  # alternative of giving the path its own option reintroduces the
  # de-duplication problem above, and because this file's pre-existing
  # SHELL:LINKER: helpers already break on a path containing a space, which is
  # the more common case. Both fail loudly at link time rather than producing a
  # binary whose registrations are quietly missing. Mach-O has no bracketing
  # pair: -force_load takes the archive directly, so the push and pop that scope
  # --whole-archive have no counterpart and must not be emitted. ld rejects them
  # outright rather than ignoring them.
  if(APPLE)
    target_link_options(
      ${target_name} PRIVATE
      "SHELL:LINKER:-force_load,$<TARGET_FILE:${archive_target}>"
    )
  elseif(MSVC AND ARG_EXPORTED)
    # Objects rather than /WHOLEARCHIVE: WINDOWS_EXPORT_ALL_SYMBOLS builds the
    # .def from the target's own objects and cannot read an archive, so a
    # whole-archived runtime would link but export nothing. COMPILE_ONLY takes
    # the usage requirements without the archive or its interface link options:
    # a /WHOLEARCHIVE among them is processed ahead of these objects and pulls
    # the same members out of the archive again, which is a duplicate symbol.
    # The ordinary link below is not needed: the objects are direct inputs of
    # this link, so a rebuilt archive cannot leave stale contents behind.
    target_sources(${target_name} PRIVATE $<TARGET_OBJECTS:${archive_target}>)
    target_link_libraries(
      ${target_name} PRIVATE $<COMPILE_ONLY:${archive_target}>
    )
    return()
  elseif(MSVC)
    target_link_options(
      ${target_name} PRIVATE
      "LINKER:/WHOLEARCHIVE:$<TARGET_FILE:${archive_target}>"
    )
  else()
    target_link_options(
      ${target_name}
      PRIVATE
      "LINKER:--push-state,--whole-archive,$<TARGET_FILE:${archive_target}>,--pop-state"
    )
  endif()
  # Also link it the ordinary way. A link option naming a file is not a build
  # prerequisite, so on its own it lets the archive be rebuilt while the library
  # bundling it keeps the previous contents, which is a stale registration
  # rather than a build error.
  target_link_libraries(${target_name} PRIVATE ${archive_target})
endfunction()

# Ensure that the load-time constructor functions run. By default, the linker
# would remove them since there are no other references to them.
function(executorch_target_link_options_shared_lib target_name)
  # A shared library cannot be retained with --whole-archive: that flag only
  # governs how an archive's members are pulled in, so the library is still
  # subject to --as-needed and gets dropped along with its registration
  # constructor. Export scoped --no-as-needed retention instead, which is what
  # actually keeps a registration-only shared library on the link line.
  get_target_property(_target_type ${target_name} TYPE)
  # A Windows DLL is retained by its anchor, which
  # executorch_target_shipped_runtime_path adds together with the /INCLUDE its
  # consumers need; a DLL without one has nothing to reference.
  if(_target_type STREQUAL "SHARED_LIBRARY" AND MSVC)
    return()
  endif()
  # A shared library is never an archive, so the archive handling below does not
  # apply to one on any platform. On Apple it actively harms: -force_load on a
  # shared library makes every consumer absorb a copy of its contents, which put
  # a second operator registry inside the runtime library.
  if(_target_type STREQUAL "SHARED_LIBRARY")
    # Mach-O keeps a library named on the link line whether or not anything
    # references it, so there is nothing to counter and ld rejects the GNU
    # flags.
    if(NOT APPLE)
      target_link_options(
        ${target_name}
        INTERFACE
        # One option with the library inside it, for two reasons. A SHELL:
        # string would split on spaces and break a path containing one, and
        # separate options repeat identical text that CMake de-duplicates, which
        # silently leaves every library after the first outside any
        # --no-as-needed scope.
        "LINKER:--push-state,--no-as-needed,$<TARGET_FILE:${target_name}>,--pop-state"
      )
    endif()
    # Retention is fully handled above, and applying whole-archive to a shared
    # library below would do nothing: that flag governs archive member
    # extraction, and this target is not an archive.
    return()
  endif()
  if(APPLE)
    executorch_macos_kernel_link_options(${target_name})
  elseif(MSVC)
    executorch_msvc_kernel_link_options(${target_name})
  else()
    executorch_kernel_link_options(${target_name})
  endif()
endfunction()

function(target_link_options_gc_sections target_name)
  if(APPLE)
    target_link_options(${target_name} PRIVATE "LINKER:-dead_strip")
  elseif(WIN32)
    target_link_options(${target_name} PRIVATE "LINKER:/OPT:REF")
  else()
    target_link_options(${target_name} PRIVATE "LINKER:--gc-sections")
  endif()
endfunction()

function(resolve_python_executable)
  if(NOT PYTHON_EXECUTABLE)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    set(PYTHON_EXECUTABLE
        ${Python3_EXECUTABLE}
        PARENT_SCOPE
    )
  endif()
endfunction()

# find_package(Torch CONFIG REQUIRED) replacement for targets that have a
# header-only Torch dependency.
#
# Unlike find_package(Torch ...), this will only set TORCH_INCLUDE_DIRS in the
# parent scope. In particular, it will NOT set any of the following: -
# TORCH_FOUND - TORCH_LIBRARY - TORCH_CXX_FLAGS
function(find_package_torch_headers)
  # We implement this way rather than using find_package so that
  # cross-compilation can still use the host's installed copy of torch, since
  # the headers should be fine.
  get_torch_base_path(TORCH_BASE_PATH)
  set(TORCH_INCLUDE_DIRS
      "${TORCH_BASE_PATH}/include;${TORCH_BASE_PATH}/include/torch/csrc/api/include"
      PARENT_SCOPE
  )
endfunction()

# Return the base path to the installed Torch Python library in outVar.
function(get_torch_base_path outVar)
  if(NOT PYTHON_EXECUTABLE)
    resolve_python_executable()
  endif()
  execute_process(
    COMMAND
      "${PYTHON_EXECUTABLE}" -c
      "import importlib.util; print(importlib.util.find_spec('torch').submodule_search_locations[0])"
    OUTPUT_VARIABLE _tmp_torch_path
    ERROR_VARIABLE _tmp_torch_path_error
    RESULT_VARIABLE _tmp_torch_path_result COMMAND_ECHO STDERR
    OUTPUT_STRIP_TRAILING_WHITESPACE
  )
  if(NOT _tmp_torch_path_result EQUAL 0)
    message("Error while adding torch to CMAKE_PREFIX_PATH. "
            "Exit code: ${_tmp_torch_path_result}"
    )
    message("Output:\n${_tmp_torch_path}")
    message(FATAL_ERROR "Error:\n${_tmp_torch_path_error}")
  endif()
  set(${outVar}
      ${_tmp_torch_path}
      PARENT_SCOPE
  )
endfunction()

# Add the Torch CMake configuration to CMAKE_PREFIX_PATH so that find_package
# can find Torch.
function(add_torch_to_cmake_prefix_path)
  get_torch_base_path(_tmp_torch_path)
  list(APPEND CMAKE_PREFIX_PATH "${_tmp_torch_path}")
  set(CMAKE_PREFIX_PATH
      "${CMAKE_PREFIX_PATH}"
      PARENT_SCOPE
  )
endfunction()

# Replacement for find_package(Torch CONFIG REQUIRED); sets up CMAKE_PREFIX_PATH
# first and only does the find once. If you have a header-only Torch dependency,
# use find_package_torch_headers instead!
macro(find_package_torch)
  if(NOT TARGET torch)
    add_torch_to_cmake_prefix_path()
    find_package(Torch CONFIG REQUIRED)
  endif()
  # TorchConfig gives its include dirs, compile flags and C++ standard to torch
  # only. Our targets link torch_cpu_library instead, so copy them there once,
  # also when the project found torch before calling this. This affects every
  # target in the build that links torch_cpu_library.
  if(TARGET torch_cpu_library)
    get_target_property(
      _torch_settings_copied torch_cpu_library EXECUTORCH_TORCH_SETTINGS_COPIED
    )
    if(NOT _torch_settings_copied)
      foreach(_torch_property
              INTERFACE_INCLUDE_DIRECTORIES INTERFACE_COMPILE_OPTIONS
              INTERFACE_COMPILE_FEATURES
      )
        get_target_property(_torch_value torch ${_torch_property})
        if(_torch_value)
          set_property(
            TARGET torch_cpu_library
            APPEND
            PROPERTY ${_torch_property} ${_torch_value}
          )
        endif()
      endforeach()
      set_property(
        TARGET torch_cpu_library PROPERTY EXECUTORCH_TORCH_SETTINGS_COPIED TRUE
      )
    endif()
    unset(_torch_settings_copied)
    unset(_torch_property)
    unset(_torch_value)
  endif()
endmacro()

function(executorch_target_use_torch_headers target)
  set_target_properties(${target} PROPERTIES NO_SYSTEM_FROM_IMPORTED TRUE)
  target_include_directories(${target} BEFORE PRIVATE ${TORCH_INCLUDE_DIRS})
endfunction()

# Modify ${targetName}'s INTERFACE_INCLUDE_DIRECTORIES by wrapping each entry in
# $<BUILD_INTERFACE:...> so that they work with CMake EXPORT.
function(executorch_move_interface_include_directories_to_build_time_only
         targetName
)
  get_property(
    OLD_INTERFACE_INCLUDE_DIRECTORIES
    TARGET "${targetName}"
    PROPERTY INTERFACE_INCLUDE_DIRECTORIES
  )
  set(FIXED_INTERFACE_INCLUDE_DIRECTORIES)
  foreach(dir ${OLD_INTERFACE_INCLUDE_DIRECTORIES})
    list(APPEND FIXED_INTERFACE_INCLUDE_DIRECTORIES $<BUILD_INTERFACE:${dir}>)
  endforeach()
  set_property(
    TARGET "${targetName}" PROPERTY INTERFACE_INCLUDE_DIRECTORIES
                                    ${FIXED_INTERFACE_INCLUDE_DIRECTORIES}
  )
endfunction()

function(executorch_add_prefix_to_public_headers targetName prefix)
  get_property(
    OLD_PUBLIC_HEADERS
    TARGET "${targetName}"
    PROPERTY PUBLIC_HEADER
  )
  set(FIXED_PUBLIC_HEADERS)
  foreach(header ${OLD_PUBLIC_HEADERS})
    list(APPEND FIXED_PUBLIC_HEADERS "${prefix}${header}")
  endforeach()
  set_property(
    TARGET "${targetName}" PROPERTY PUBLIC_HEADER ${FIXED_PUBLIC_HEADERS}
  )
endfunction()

# -----------------------------------------------------------------------------
# MLX metallib distribution helper
# -----------------------------------------------------------------------------
# Copies mlx.metallib next to the target executable so MLX can find it at
# runtime.
#
# MLX uses dladdr() to find the directory containing the binary with MLX code,
# then looks for mlx.metallib in that directory. When MLX is statically linked
# into an executable or shared library, this function ensures the metallib is
# colocated with that binary.
#
# Usage: executorch_target_copy_mlx_metallib(my_executable)
#
function(executorch_target_copy_mlx_metallib target)
  if(EXECUTORCH_BUILD_MLX)
    if(DEFINED MLX_METALLIB_PATH AND EXISTS "${MLX_METALLIB_PATH}")
      add_custom_command(
        TARGET ${target}
        POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "${MLX_METALLIB_PATH}"
                "$<TARGET_FILE_DIR:${target}>/mlx.metallib"
        COMMENT "Copying mlx.metallib for ${target}"
      )
    elseif(DEFINED MLX_METALLIB_PATH)
      message(
        WARNING
          "MLX_METALLIB_PATH is set to ${MLX_METALLIB_PATH} but file does not exist. "
          "metallib will not be copied for ${target}."
      )
    endif()
  endif()
endfunction()

# Make a target resolve the ExecuTorch runtime from libexecutorch.so.
#
# Naming the shared runtime as an ordinary dependency is not enough. CMake
# orders link libraries so that an archive precedes what it depends on, which
# puts libexecutorch_core.a ahead of libexecutorch.so; the archive then
# satisfies the runtime symbols first and the target ends up with a private copy
# of the backend registry. Link options come before the ordered libraries, so
# naming the runtime there leaves the archive with nothing left to resolve.
#
# On ELF platforms --no-as-needed is needed around it, because a shared library
# with no already-referenced symbol at the point it appears can be dropped, and
# the static archive further along the line would then supply the registry after
# all. Other linkers keep the reference without it.
function(executorch_target_link_shared_runtime target_name)
  executorch_target_retain_shared_library(${target_name} executorch_shared)
endfunction()

# Put a shared library on a consumer's link line and keep it there.
#
# A library whose only purpose is to run a static initializer, such as a backend
# or an operator registration library, has no symbol the consumer references
# directly, so the linker is free to drop it from DT_NEEDED. Some linkers do
# exactly that and the initializer never runs, which shows up at runtime as a
# backend or kernel that is missing rather than as a link error.
function(executorch_target_retain_shared_library target_name library_target)
  if(NOT EXECUTORCH_BUILD_SHARED)
    return()
  endif()
  # A target with no link step of its own cannot carry this. PRIVATE link
  # options are dropped on both static and object libraries, because neither
  # links, while PRIVATE link libraries still propagate to whatever consumes
  # them as $<LINK_ONLY:...>. The consumer then gets the shared runtime with no
  # --no-as-needed around it, which is the precise condition this function
  # exists to prevent, and it fails silently: the build succeeds and the
  # registrations land in a table nothing else reads.
  #
  # Written as the set of types that CAN link rather than a list of types to
  # reject, so a target kind added later does not quietly escape.
  get_target_property(_target_type ${target_name} TYPE)
  if(NOT ${_target_type} MATCHES "^(SHARED_LIBRARY|MODULE_LIBRARY|EXECUTABLE)$")
    message(
      FATAL_ERROR
        "executorch_target_retain_shared_library(${target_name}) cannot work on a "
        "${_target_type}: it has no link step, so PRIVATE link options are dropped and "
        "${library_target} would reach a consumer without --no-as-needed, leaving its "
        "registrations in a private table. Make ${target_name} SHARED, or retain "
        "${library_target} from the target that links it."
    )
  endif()
  # The library being retained has to be one the loader can drop, or the option
  # says nothing. Only checked when it is already defined: CMake resolves link
  # libraries lazily, and a caller may legitimately name a library created later
  # in the configure, which several call sites here do.
  if(TARGET ${library_target})
    get_target_property(_library_type ${library_target} TYPE)
    if(NOT ${_library_type} STREQUAL "SHARED_LIBRARY")
      message(
        FATAL_ERROR
          "executorch_target_retain_shared_library(${target_name} ${library_target}): "
          "${library_target} is a ${_library_type}, and --no-as-needed only affects a shared "
          "library. A static or object library is linked by extraction instead, "
          "so use executorch_target_whole_archive."
      )
    endif()
  endif()
  # Scoped per library for the same reason as whole-archive above: unique option
  # text, so nothing is de-duplicated out of the retention scope. Without this a
  # registration-only library is dropped under the default --as-needed and its
  # static initializer never runs. Mach-O records a library named on the link
  # line whether or not anything references it, so there is nothing to counter
  # and ld rejects the GNU flags. Named as a link option on Apple too, because
  # CMake emits options before every ordered link library. That ordering is what
  # makes the shared runtime resolve the registry symbols ahead of a static
  # archive that also defines them, so no archive member is extracted and the
  # process keeps one registry. Measured on the GNU side: the option sits at
  # link slot 9 and the archive at 17, and the archive member is never
  # extracted. Mach-O keeps a named library regardless, so the path alone is
  # enough there and the --as-needed dance does not apply.
  if(APPLE)
    # Plain rather than SHELL:. This file already states the reason at the
    # --no-as-needed helper above: a SHELL: string splits on spaces and breaks a
    # path containing one. That helper needs SHELL: anyway because LINKER: joins
    # its arguments with commas; there is no LINKER: prefix here, so SHELL: buys
    # nothing and only takes on the space hazard.
    target_link_options(
      ${target_name} PRIVATE "$<TARGET_FILE:${library_target}>"
    )
  elseif(MSVC)
    # The Visual Studio generator emits link options after the libraries, so the
    # import library is prepended to LINK_LIBRARIES instead, as a plain path so
    # it carries no usage requirements: the runtime's
    # C10_USING_CUSTOM_GENERATED_MACROS would strip torch's dllimport from a
    # target compiling against ATen. First on the line, it resolves the runtime
    # ahead of any static core that arrives transitively. The anchor keeps a
    # registration-only DLL in the import table.
    get_target_property(_existing_link_libraries ${target_name} LINK_LIBRARIES)
    if(NOT _existing_link_libraries)
      set(_existing_link_libraries "")
    endif()
    set_property(
      TARGET ${target_name}
      PROPERTY LINK_LIBRARIES "$<TARGET_LINKER_FILE:${library_target}>"
               ${_existing_link_libraries}
    )
    target_link_options(
      ${target_name} PRIVATE
      "LINKER:/INCLUDE:$<TARGET_PROPERTY:${library_target},EXECUTORCH_ANCHOR>"
    )
    add_dependencies(${target_name} ${library_target})
    target_include_directories(
      ${target_name}
      PRIVATE $<TARGET_PROPERTY:${library_target},INTERFACE_INCLUDE_DIRECTORIES>
    )
    return()
  else()
    target_link_options(
      ${target_name}
      PRIVATE
      "LINKER:--push-state,--no-as-needed,$<TARGET_FILE:${library_target}>,--pop-state"
    )
  endif()
  target_link_libraries(${target_name} PRIVATE ${library_target})
endfunction()

# Mark a library as one the wheel ships, so it finds its siblings wherever it
# ends up. In the wheel all of these land in one directory, so "$ORIGIN" is the
# whole answer.
#
# BUILD_WITH_INSTALL_RPATH is deliberately not used. It REPLACES the build-time
# path with the install one, which drops the dependency directories CMake
# records, and in the build tree these libraries are NOT siblings: the runtime
# sits at the top while the others are in their own subdirectories. Those
# recorded directories are what resolves them there, and packaging strips them
# so nothing absolute ships. A registration-only Windows DLL stays in a
# consumer's import table only if the consumer references one of its symbols, so
# each shipped DLL exports an empty C function its consumers force-reference
# with /INCLUDE, the counterpart of --no-as-needed. Named after the shipped
# file, without any configuration postfix, so the name is the same in every
# configuration. Written out rather than left as a generator expression, because
# the link option is exported and an installed imported target has no
# OUTPUT_NAME to evaluate it against. Scheduled by
# executorch_target_shipped_runtime_path for the end of configure.
function(_executorch_add_windows_anchor target_name binary_dir)
  get_target_property(_name ${target_name} OUTPUT_NAME)
  if(NOT _name)
    set(_name ${target_name})
  endif()
  set(_anchor "executorch_anchor_${_name}")
  set(_anchor_source "${binary_dir}/${target_name}_anchor.cpp")
  # Written now rather than with file(GENERATE): this runs in the top-level
  # directory, and a generated file is only known as such in the directory that
  # generates it, so the target's own directory would look for it on disk.
  file(CONFIGURE OUTPUT "${_anchor_source}" CONTENT
       "extern \"C\" __declspec(dllexport) void ${_anchor}(void) {}\n"
  )
  target_sources(${target_name} PRIVATE "${_anchor_source}")
  set_target_properties(
    ${target_name} PROPERTIES EXECUTORCH_ANCHOR "${_anchor}"
  )
  target_link_options(${target_name} INTERFACE "LINKER:/INCLUDE:${_anchor}")
endfunction()

function(executorch_target_shipped_runtime_path target_name)
  if(WIN32)
    # No export annotations in the runtime, so each shipped component DLL
    # exports all of its symbols, plus a C anchor consumers force-reference to
    # keep it loaded. A target that set WINDOWS_EXPORT_ALL_SYMBOLS OFF exports
    # through its own annotations and keeps that choice.
    get_target_property(_export_all ${target_name} WINDOWS_EXPORT_ALL_SYMBOLS)
    if(NOT DEFINED _export_all OR _export_all STREQUAL "_export_all-NOTFOUND")
      set_target_properties(
        ${target_name} PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON
      )
    endif()
    # The anchor is named after the shipped file, which some targets name only
    # after this call (the optimized kernels are renamed once gen_operators_lib
    # returns), so it is added when configuration ends.
    cmake_language(
      EVAL
      CODE
      "cmake_language(DEFER DIRECTORY [[${CMAKE_SOURCE_DIR}]] CALL _executorch_add_windows_anchor [[${target_name}]] [[${CMAKE_CURRENT_BINARY_DIR}]])"
    )
    return()
  endif()
  # Mach-O spells the same idea @loader_path.
  if(APPLE)
    set(_origin "@loader_path")
  else()
    set(_origin "$ORIGIN")
  endif()
  # Appended rather than assigned, because a caller may have set INSTALL_RPATH
  # to reach its own dependencies and replacing it silently drops them from the
  # installed library. The origin entry goes first, since the shipped libraries
  # sit beside this target, and anything the caller asked for follows as a
  # fallback.
  get_target_property(
    _executorch_existing_install_rpath ${target_name} INSTALL_RPATH
  )
  if(NOT _executorch_existing_install_rpath)
    set(_executorch_existing_install_rpath "${CMAKE_INSTALL_RPATH}")
  endif()
  set(_executorch_install_rpath "${_origin}")
  foreach(_entry IN LISTS _executorch_existing_install_rpath)
    if(NOT _entry STREQUAL "${_origin}")
      list(APPEND _executorch_install_rpath "${_entry}")
    endif()
  endforeach()
  set_target_properties(
    ${target_name} PROPERTIES BUILD_RPATH "${_origin}"
                              INSTALL_RPATH "${_executorch_install_rpath}"
  )
endfunction()

# Give a target a runtime search path that reaches libexecutorch.so in both
# layouts it can end up in.
#
# The two layouts put the runtime in different places. A wheel keeps it in the
# package's own lib/ directory, a fixed number of levels above wherever the
# target lands. A normal install puts it in the prefix library directory
# instead, which that relative path does not reach, so both routes are recorded.
#
# `wheel_subdir` is where the target lands inside the package, below
# executorch/, and gives the wheel route. `install_destination` is the
# DESTINATION its own install() rule uses, and gives the install route. Both are
# needed because the two are not the same shape everywhere: most targets install
# prefix relative while the Qualcomm ones install under the library directory,
# and deriving one from the other put two libraries' search paths a component
# off.
function(executorch_target_shared_runtime_path target_name wheel_subdir
         install_destination
)
  if(NOT EXECUTORCH_BUILD_SHARED)
    return()
  endif()
  # Mach-O spells the token differently and takes a list rather than a colon
  # joined string, so both differ here while the mechanism does not.
  if(APPLE)
    set(_origin "@loader_path")
    set(_separator ";")
  else()
    set(_origin "$ORIGIN")
    set(_separator ":")
  endif()
  # Up out of the subdirectory, then into the package's lib/.
  string(REGEX REPLACE "[^/]+" ".." _up "${wheel_subdir}")
  set(_paths "${_origin}/${_up}/lib")
  # A checkout has neither the wheel directory nor the install prefix, and the
  # only place the runtime exists is the package directory, which is a symlink
  # farm. The loader resolves the origin token against the real path, so
  # reaching it takes the same hops plus src/executorch. Emitting it here keeps
  # a source build working without a post-link rewrite, which needs a tool the
  # install path does not provide.
  string(APPEND _paths "${_separator}${_origin}/${_up}/src/executorch/lib")
  # Made absolute lexically, so a destination that is already absolute, as a
  # ${CMAKE_INSTALL_LIBDIR} based one becomes, is handled the same as a prefix
  # relative one.
  #
  # Not file(REAL_PATH): it resolves symlinks on this side only, while the
  # library directory on the other side of the subtraction stays unresolved, so
  # a symlinked prefix produced a path that climbed out of the install tree and
  # named the link itself. Measured with a symlinked prefix, where the answer
  # should be three hops up: REAL_PATH gave $ORIGIN/../../../../../prefix/lib64
  # and this gives $ORIGIN/../../../. It also dev-warns once per call site on a
  # directory that does not exist until install time, which is every call in a
  # clean build.
  cmake_path(
    ABSOLUTE_PATH
    install_destination
    BASE_DIRECTORY
    "${CMAKE_INSTALL_PREFIX}"
    NORMALIZE
    OUTPUT_VARIABLE
    _installed_dir
  )
  file(RELATIVE_PATH _to_libdir "${_installed_dir}"
       "${CMAKE_INSTALL_FULL_LIBDIR}"
  )
  string(APPEND _paths "${_separator}${_origin}/${_to_libdir}")
  get_target_property(_existing ${target_name} INSTALL_RPATH)
  if(_existing)
    set(_paths "${_existing}${_separator}${_paths}")
  endif()
  # Collapse repeats here rather than at a call site. A caller that already set
  # a runtime path may name a hop this function also emits, and the shipped
  # extension carried $ORIGIN/../../src/executorch/lib twice for exactly that
  # reason, so the loader searched one nonexistent directory twice on every
  # load. This is the only point where both contributions are present, so doing
  # it here covers every caller rather than one.
  #
  # Order is preserved, which matters: the loader searches in sequence, so the
  # wheel's own lib/ has to stay ahead of any fallback.
  string(REPLACE "${_separator}" ";" _deduplicated "${_paths}")
  list(REMOVE_DUPLICATES _deduplicated)
  string(REPLACE ";" "${_separator}" _paths "${_deduplicated}")
  set_target_properties(
    ${target_name} PROPERTIES BUILD_RPATH "${_paths}" INSTALL_RPATH "${_paths}"
  )
endfunction()

# Apply the SONAME policy for a library the project ships.
#
# A distribution package needs a versioned SONAME: it installs
# libexecutorch.so.1 into a system directory where independent packages link it,
# and the version is what lets a later major coexist during an upgrade. That is
# why the shared library support carries VERSION and SOVERSION.
#
# A wheel is the opposite case: the library and everything linking it ship
# together and are replaced together, and a versioned name actively hurts
# because find_library(executorch) matches libexecutorch.so and not
# libexecutorch.so.1. A symlink is not an alternative, since a zip has no
# portable symlink support.
function(executorch_target_soname_policy target_name)
  # Mach-O records the path a library expects to live at, and a consumer copies
  # that path verbatim, so a library shipped somewhere other than where it was
  # built is unfindable unless the recorded name is relative to whoever loads
  # it. Set that before the wheel check, because the wheel is exactly the case
  # that relocates.
  if(APPLE)
    set_target_properties(${target_name} PROPERTIES INSTALL_NAME_DIR "@rpath")
  endif()
  if(EXECUTORCH_BUILD_WHEEL_DO_NOT_USE)
    return()
  endif()
  # The top level version, not this directory's. project() leaves
  # PROJECT_VERSION empty when called without VERSION and does so in the calling
  # scope, so a backend that declares its own project so it can build standalone
  # read as versionless even when the top level had set a version, and shipped
  # an unversioned delegate beside a runtime carrying a major. An old
  # application could then pair the new delegate with the old runtime, which is
  # the split registry this whole policy exists to prevent.
  #
  # Still guarded: building that backend on its own leaves no top level version
  # either, and an empty one produces a file named libfoo.so. with a trailing
  # dot baked into the soname.
  if(CMAKE_PROJECT_VERSION)
    set_target_properties(
      ${target_name} PROPERTIES VERSION "${CMAKE_PROJECT_VERSION}"
                                SOVERSION "${CMAKE_PROJECT_VERSION_MAJOR}"
    )
  endif()
endfunction()

# Create and install a shared library composed from dependency libraries. The
# target links the provided dependencies and carries the project's SONAME
# policy.
function(executorch_add_shared_library target_name)
  set(empty_source_name "${target_name}_empty.cpp")
  file(
    GENERATE
    OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/${empty_source_name}"
    CONTENT "// intentionally empty\n"
  )
  add_library(
    ${target_name} SHARED "${CMAKE_CURRENT_BINARY_DIR}/${empty_source_name}"
  )
  # The dependencies are linked plainly, without a retention option, because
  # each one already carries its own INTERFACE whole-archive option and so pulls
  # its registration objects in when linked. The empty source above exists only
  # to give this library a translation unit.
  #
  # Nothing here can verify that invariant: CMake cannot tell at configure time
  # whether every transitive dependency carries the option. It is checked where
  # it is observable instead, by the release checks asserting exactly one owner
  # per component in the shipped artifact, which is what fails if extraction
  # stops working.
  if(ARGN)
    target_link_libraries(${target_name} PRIVATE ${ARGN})
  endif()
  set_target_properties(${target_name} PROPERTIES LINKER_LANGUAGE CXX)
  executorch_target_soname_policy(${target_name})
  install(
    TARGETS ${target_name}
    EXPORT ExecuTorchTargets
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  )
endfunction()

# These Python extensions remain SHARED because other ET targets link them. On
# Unix, create them without the embedding library required by
# pybind11_add_module(SHARED): Python symbols resolve from the loading
# interpreter.
function(executorch_add_pybind_module target)
  if(MSVC)
    pybind11_add_module(${target} SHARED ${ARGN})
    return()
  endif()

  add_library(${target} SHARED ${ARGN})
  target_link_libraries(${target} PRIVATE pybind11::module)
  pybind11_extension(${target})

  if(NOT DEFINED CMAKE_CXX_VISIBILITY_PRESET)
    set_target_properties(${target} PROPERTIES CXX_VISIBILITY_PRESET hidden)
  endif()
  if(NOT DEFINED CMAKE_CUDA_VISIBILITY_PRESET)
    set_target_properties(${target} PROPERTIES CUDA_VISIBILITY_PRESET hidden)
  endif()
  if(NOT DEFINED CMAKE_INTERPROCEDURAL_OPTIMIZATION)
    target_link_libraries(${target} PRIVATE pybind11::lto)
  endif()
  if(DEFINED CMAKE_BUILD_TYPE)
    string(TOUPPER "${CMAKE_BUILD_TYPE}" _build_type)
    if(NOT _build_type MATCHES "DEBUG|RELWITHDEBINFO|NONE")
      pybind11_strip(${target})
    endif()
  endif()
  if(APPLE)
    target_link_options(${target} PRIVATE "LINKER:-undefined,dynamic_lookup")
  endif()
endfunction()
