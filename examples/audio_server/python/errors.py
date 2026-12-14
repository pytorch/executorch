# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""OpenAI-shaped API errors for the ExecuTorch audio server."""

from __future__ import annotations


class APIError(Exception):
    def __init__(
        self,
        status: int,
        message: str,
        err_type: str,
        code: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.message = message
        self.err_type = err_type
        self.code = code

    def body(self) -> dict[str, dict[str, str | None]]:
        return {
            "error": {
                "message": self.message,
                "type": self.err_type,
                "code": self.code,
            }
        }


class ModelNotFound(APIError):
    def __init__(self, requested: str, served: str) -> None:
        super().__init__(
            status=404,
            message=f"Model {requested!r} not found. This server serves {served!r}.",
            err_type="invalid_request_error",
            code="model_not_found",
        )


class UnsupportedParameter(APIError):
    def __init__(self, message: str) -> None:
        super().__init__(
            status=400,
            message=message,
            err_type="invalid_request_error",
            code="unsupported_parameter",
        )


class InvalidValue(APIError):
    def __init__(self, message: str, code: str = "invalid_value") -> None:
        super().__init__(
            status=400,
            message=message,
            err_type="invalid_request_error",
            code=code,
        )


class SynthesisError(APIError):
    def __init__(self, detail: str, code: str | None = None) -> None:
        super().__init__(
            status=500,
            message=f"Synthesis failed: {detail}",
            err_type="server_error",
            code=code,
        )
