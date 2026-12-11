/* Copyright 2026 Arm Limited and/or its affiliates.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
SECTION_DATA_PROLOGUE(bundle_data,,)
{
    . = ALIGN(16);
    KEEP(*(bundle_data))
} GROUP_DATA_LINK_IN(SAMPLE_BUNDLE, SAMPLE_BUNDLE)
