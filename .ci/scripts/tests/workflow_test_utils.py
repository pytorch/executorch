# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import re


def evaluate_condition(expression, event, ref, paths, sampled=False, fork=False):
    expression = expression.strip().removeprefix("${{").removesuffix("}}")
    values = {
        "github.event.pull_request.head.repo.full_name": (
            "fork/executorch" if fork else "pytorch/executorch"
        ),
        "github.event.pull_request.head.repo.fork": fork,
        "needs.changed-files.outputs.changed-files": paths,
        "needs.run-decision.outputs.is-full-run": str(sampled).lower(),
        "github.repository": "pytorch/executorch",
        "github.event_name": event,
        "github.ref": ref,
    }
    for name, value in values.items():
        expression = expression.replace(name, repr(value))
    expression = expression.replace("&&", " and ").replace("||", " or ")
    expression = re.sub(r"!(?!=)", " not ", expression)
    return bool(
        eval(
            "(" + expression.strip() + ")",
            {"__builtins__": {}},
            {
                "contains": lambda value, part: part in value,
                "startsWith": str.startswith,
            },
        )
    )
