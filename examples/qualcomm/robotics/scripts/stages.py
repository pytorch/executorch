# Copyright (c) Qualcomm Innovation Center, Inc.
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


from enum import Enum


class Stage(str, Enum):
    EXPORTED = "exported"

    # Its value, for --stages, its --help, and the names derived from a stage, where a
    # str mix-in enum would format as Stage.EXPORTED.
    def __str__(self) -> str:
        return self.value
