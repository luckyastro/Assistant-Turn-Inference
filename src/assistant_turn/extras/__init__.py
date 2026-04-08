# Copyright 2026 Assistant-Turn-Inference contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Cross-cutting helpers — and there are very few, which is the point.

A training project needs dataset merging, label masking, loss plotting, parameter
counting, dtype negotiation. None of that applies once the weights are fixed. What
survives is the chat template and its slot formatters, because the template is the one
thing inference must reproduce **exactly** as training rendered it.
"""

from .formatter import (
    EmptyFormatter,
    Formatter,
    FunctionFormatter,
    StringFormatter,
    ToolFormatter,
)
from .logging import get_logger
from .template import QWEN3_NOTHINK_TEMPLATE, TEMPLATES, Template
from .types import SLOTS, Role


__all__ = [
    "QWEN3_NOTHINK_TEMPLATE",
    "SLOTS",
    "TEMPLATES",
    "EmptyFormatter",
    "Formatter",
    "FunctionFormatter",
    "Role",
    "StringFormatter",
    "Template",
    "ToolFormatter",
    "get_logger",
]
