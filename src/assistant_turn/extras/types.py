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

"""The two types the template layer is built out of."""

from enum import StrEnum, unique


#: One element of a template's format string: literal text, `{"token": ...}`, or
#: `{"eos_token"}`. A template is a handful of these per role.
SLOTS = list[str | set[str] | dict[str, str]]


@unique
class Role(StrEnum):
    """Who is speaking.

    `USER` and `ASSISTANT` are the two that matter here — the boundary between them is
    where generation starts. The rest exist because the template renders them and a
    conversation loaded from disk may contain them.
    """

    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"
    FUNCTION = "function_call"
    OBSERVATION = "observation"
