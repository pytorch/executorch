# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

execute_process(
  COMMAND "${NM}" -D --defined-only --format=posix "${MODULE}"
  RESULT_VARIABLE status
  OUTPUT_VARIABLE symbols
  OUTPUT_STRIP_TRAILING_WHITESPACE
)
if(NOT status EQUAL 0 OR NOT symbols MATCHES
                         "^PyInit__audio [A-Za-z] [0-9a-fA-F]+ [0-9a-fA-F]+$"
)
  message(FATAL_ERROR "Expected only PyInit__audio; got: ${symbols}")
endif()
