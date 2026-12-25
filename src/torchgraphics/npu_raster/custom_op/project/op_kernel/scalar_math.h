// Copyright 2026 TorchGraphics Contributors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

namespace ascrip {

// Typed floor remainder: valid domain excludes zero and signed-minimum / -1.
// Correct only a nonzero remainder whose sign differs from the divisor. The
// correction stays between zero and the divisor and cannot overflow T.
//
// It is written twice because the attributes do not compose. A `__simt_vf__` body may only call
// a `__simt_callee__` function, and a `__simt_callee__` function may only be called by one, so
// a single definition carrying both is callable from SIMT and from nowhere else.
// `cce/host.py` picks the namespace from the function it is printing into, and
// helper consistency checks checks that the two bodies stay identical.
template <typename T>
__aicore__ inline T FloorMod(T a, T b)
{
    T r = a % b;
    return r != 0 && ((r < 0) != (b < 0)) ? r + b : r;
}

namespace simt {

template <typename T>
__simt_callee__ inline T FloorMod(T a, T b)
{
    T r = a % b;
    return r != 0 && ((r < 0) != (b < 0)) ? r + b : r;
}

}  // namespace simt

}  // namespace ascrip
