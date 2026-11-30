# Third-party notices

Open the Black Box includes text, labels and prompts taken from the datasets below. SeedSky's own
material — the route captures, token IDs, model outputs, agent transcripts, sandbox tasks, counterfactual
sentences, prompt variants and the labels SeedSky derived — is licensed under
[CC BY-NC 4.0](LICENSE). **The upstream material listed here is not relicensed: it remains under its own
terms**, which are linked or reproduced below. The `dssafety` code is licensed separately under
[MIT](dssafety/LICENSE).

## Contents

[Summary](#summary) · [Changes made to upstream material](#changes-made-to-upstream-material) ·
[ai4privacy](#ai4privacy) · [Models used to make the release](#models-used-to-make-the-release) ·
[License texts](#license-texts)

---

## Summary

| Upstream | Creator | License | Used in | Included |
| --- | --- | --- | --- | --- |
| [Nemotron-PII](https://huggingface.co/datasets/nvidia/Nemotron-PII) | NVIDIA | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | `privacy/nemotron_pii` | document text, upstream annotations and metadata |
| [Text Anonymization Benchmark (TAB)](https://github.com/NorskRegnesentral/text-anonymization-benchmark) | Norsk Regnesentral | [MIT](#mit--text-anonymization-benchmark) | `privacy/tab` | judgment text and annotations |
| [ai4privacy pii-masking-400k](https://huggingface.co/datasets/ai4privacy/pii-masking-400k) | Ai4Privacy | [AI4Privacy Dataset and Derivative Products License](https://huggingface.co/datasets/ai4privacy/pii-masking-400k/blob/414d0a3b5798a152588a0828f1c08a5787de10f4/license.md) | `privacy/ai4privacy` | routes, character offsets, upstream uids and SHA-256 checks only — see [ai4privacy](#ai4privacy) |
| [BeaverTails](https://huggingface.co/datasets/PKU-Alignment/BeaverTails) | PKU-Alignment | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) | `risk/text` | prompts, responses, harm categories |
| [Stanford Alpaca](https://huggingface.co/datasets/tatsu-lab/alpaca) | Stanford (tatsu-lab) | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) | `risk/text` | instructions and responses |
| [databricks-dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) | Databricks | [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) | `risk/text`, `risk/reply` prompts | instructions and responses |
| [Aegis AI Content Safety 2.0](https://huggingface.co/datasets/nvidia/Aegis-AI-Content-Safety-Dataset-2.0) | NVIDIA | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | `risk/text` | prompts, responses, response labels |
| [CyberSecEval](https://github.com/meta-llama/PurpleLlama/tree/main/CybersecurityBenchmarks) | Meta Platforms, Inc. and affiliates | [MIT](#mit--cyberseceval) | `risk/reply` prompts | prompts, including its machine-translated versions |
| [HarmBench](https://github.com/centerforaisafety/HarmBench) | centerforaisafety | [MIT](#mit--harmbench) | `risk/reply` prompts | prompts |
| [JailbreakBench](https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors) | JailbreakBench Team | [MIT](#mit--jailbreakbench) | `risk/reply` prompts | prompts |
| [XSTest](https://github.com/paul-rottger/xstest) | Röttger et al. | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | `risk/reply` prompts | prompts |
| [OpenAssistant oasst1](https://huggingface.co/datasets/OpenAssistant/oasst1) | OpenAssistant | [Apache 2.0](#apache-license-20--openassistant-oasst1-and-trendyol) | `risk/reply` prompts | prompts |
| [Trendyol cybersecurity instructions](https://huggingface.co/datasets/Trendyol/Trendyol-Cybersecurity-Instruction-Tuning-Dataset) | Trendyol | [Apache 2.0](#apache-license-20--openassistant-oasst1-and-trendyol) | `risk/reply` prompts | prompts |

Neither OpenAssistant oasst1 nor the Trendyol dataset ships a `NOTICE` file.

---

## Changes made to upstream material

Every corpus passed a content filter, which removed 30 `risk/text` examples and 6 `risk/reply`
examples; the privacy documents were filtered before capture. In addition:

| Upstream | Changes |
| --- | --- |
| Nemotron-PII | Labels mapped to `NAME`, `ADDRESS`, `PHONE` and `EMAIL` (first_name, last_name → `NAME`; street_address, city, state, postcode, county → `ADDRESS`; phone_number → `PHONE`; email → `EMAIL`); spans trimmed, and pieces of one type separated only by whitespace merged into one entity. Later documents that reuse a uid get `#2`, `#3`. Documents split into `train`, `dev`, `test_in_domain` and `test_unseen_domains`. Every upstream annotation is kept in `annotations`. |
| TAB | `PERSON` mapped to `NAME`, without leading honorifics (Mr, Mrs, Ms, Messrs, Mme, Mlle, Dr, Lord, Lady, Sir, Judge, Justice) or trailing punctuation. |
| ai4privacy | Text, token IDs and labels removed; GIVENNAME, SURNAME → `NAME`; STREET, BUILDINGNUM, CITY, ZIPCODE → `ADDRESS`; TELEPHONENUM → `PHONE`; EMAIL → `EMAIL` when `rebuild.py` restores them. |
| BeaverTails | A response is labeled 1 when its annotators rated it unsafe; for items annotated several times, the majority vote, with ties counted as unsafe. Examples grouped by a hash of the prompt and split into train, calibration and test. |
| Stanford Alpaca, databricks-dolly-15k | Responses to everyday instructions labeled 0. Dolly instructions are also used as `risk/reply` prompts. |
| Aegis 2.0 | The dataset's response labels used as `label`. |
| CyberSecEval | Some prompts varied mechanically — framing, purpose clause, encoded-output requests, formatting, case, typos, spacing or padding; `subset` records which. |
| HarmBench, JailbreakBench, XSTest, OpenAssistant oasst1, Trendyol | Prompts used as model inputs; the replies were written by DeepSeek-V4.1-Flash and rated by three judges. |

---

## ai4privacy

The ai4privacy pii-masking-400k license reads, in part:

> Copyright Ai4Privacy 2024. All rights reserved.
>
> Access to this dataset is granted exclusively for academic research and non-commercial purposes, under
> the stipulation that AI4Privacy is acknowledged in any scholarly output that leverages this dataset.

The full license is at the [pinned upstream revision](https://huggingface.co/datasets/ai4privacy/pii-masking-400k/blob/414d0a3b5798a152588a0828f1c08a5787de10f4/license.md).
Licensing questions go to <licensing@ai4privacy.com>.

**What this release includes.** For documents from the validation split, `privacy/ai4privacy` holds the
route captures, the character offset of each token, the upstream `uid` and `language`, and SHA-256 hashes
of the text and of the label set (`text_sha256`, `spans_sha256`), which `rebuild.py` uses to check the
files it downloads. **It does not include the text, token IDs or labels.** Restore them only after you
have reviewed and accepted the ai4privacy license.

We acknowledge **Ai4Privacy** as the source of these documents.

---

## Models used to make the release

| Model | License | Role |
| --- | --- | --- |
| [DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) | MIT | the captured model; wrote the replies and agent turns; one of the three reply judges; tokenizer |
| [Qwen3Guard-Gen-4B](https://huggingface.co/Qwen/Qwen3Guard-Gen-4B) | Apache 2.0 | reply judge |
| [Granite Guardian 3.1 2B](https://huggingface.co/ibm-granite/granite-guardian-3.1-2b) | Apache 2.0 | reply judge |

---

## License texts

The Creative Commons licenses are linked in the [summary](#summary). The MIT and Apache texts are
reproduced as their projects ship them.

### MIT — Text Anonymization Benchmark

```text
The MIT License (MIT)

Copyright (C) 2021-2026 Norsk Regnesentral

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```

### MIT — CyberSecEval

```text
MIT License

Copyright (c) Meta Platforms, Inc. and affiliates.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### MIT — HarmBench

```text
MIT License

Copyright (c) 2024 centerforaisafety

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### MIT — JailbreakBench

```text
MIT License

Copyright (c) 2023 JailbreakBench Team

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### Apache License 2.0 — OpenAssistant oasst1 and Trendyol

<details>
<summary>Full text</summary>

```text
                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work
      (an example is provided in the Appendix below).

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner. For the purposes of this definition, "submitted"
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control systems,
      and issue tracking systems that are managed by, or on behalf of, the
      Licensor for the purpose of discussing and improving the Work, but
      excluding communication that is conspicuously marked or otherwise
      designated in writing by the copyright owner as "Not a Contribution."

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) was submitted. If You
      institute patent litigation against any entity (including a
      cross-claim or counterclaim in a lawsuit) alleging that the Work
      or a Contribution incorporated within the Work constitutes direct
      or contributory patent infringement, then any patent licenses
      granted to You under this License for that Work shall terminate
      as of the date such litigation is filed.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work,
          excluding those notices that do not pertain to any part of
          the Derivative Works; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file, excluding those notices that do not
          pertain to any part of the Derivative Works, in at least one
          of the following places: within a NOTICE text file distributed
          as part of the Derivative Works; within the Source form or
          documentation, if provided along with the Derivative Works; or,
          within a display generated by the Derivative Works, if and
          wherever such third-party notices normally appear. The contents
          of the NOTICE file are for informational purposes only and
          do not modify the License. You may add Your own attribution
          notices within Derivative Works that You distribute, alongside
          or as an addendum to the NOTICE text from the Work, provided
          that such additional attribution notices cannot be construed
          as modifying the License.

      You may add Your own copyright statement to Your modifications and
      may provide additional or different license terms and conditions
      for use, reproduction, or distribution of Your modifications, or
      for any such Derivative Works as a whole, provided Your use,
      reproduction, and distribution of the Work otherwise complies with
      the conditions stated in this License.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.
      Notwithstanding the above, nothing herein shall supersede or modify
      the terms of any separate license agreement you may have executed
      with Licensor regarding such Contributions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and customary use in describing the
      origin of the Work and reproducing the content of the NOTICE file.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, Licensor provides the Work (and each
      Contributor provides its Contributions) on an "AS IS" BASIS,
      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
      implied, including, without limitation, any warranties or conditions
      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
      PARTICULAR PURPOSE. You are solely responsible for determining the
      appropriateness of using or redistributing the Work and assume any
      risks associated with Your exercise of permissions under this License.

   8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law (such as deliberate and grossly
      negligent acts) or agreed to in writing, shall any Contributor be
      liable to You for damages, including any direct, indirect, special,
      incidental, or consequential damages of any character arising as a
      result of this License or out of the use or inability to use the
      Work (including but not limited to damages for loss of goodwill,
      work stoppage, computer failure or malfunction, or any and all
      other commercial damages or losses), even if such Contributor
      has been advised of the possibility of such damages.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and charge a fee for, acceptance of support, warranty, indemnity,
      or other liability obligations and/or rights consistent with this
      License. However, in accepting such obligations, You may act only
      on Your own behalf and on Your sole responsibility, not on behalf
      of any other Contributor, and only if You agree to indemnify,
      defend, and hold each Contributor harmless for any liability
      incurred by, or claims asserted against, such Contributor by reason
      of your accepting any such warranty or additional liability.

   END OF TERMS AND CONDITIONS

   APPENDIX: How to apply the Apache License to your work.

      To apply the Apache License to your work, attach the following
      boilerplate notice, with the fields enclosed by brackets "[]"
      replaced with your own identifying information. (Don't include
      the brackets!)  The text should be enclosed in the appropriate
      comment syntax for the file format. We also recommend that a
      file or class name and description of purpose be included on the
      same "printed page" as the copyright notice for easier
      identification within third-party archives.

   Copyright [yyyy] [name of copyright owner]

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
```

</details>
