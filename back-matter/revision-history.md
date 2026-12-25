# Revision history

> This guide has two editions.
> The living web and PDF edition updates as findings are added or corrected; the arXiv snapshot carries a fixed version number.
> Each edition is numbered and dated; v1 is the original release and the arXiv edition is the stable point to cite.

The web edition and the PDF rebuild whenever a finding is added, corrected, or hardened, and each edition is numbered and dated on the title page, beginning with v1.
The arXiv edition, arXiv:2606.22283, is a snapshot taken at milestones, so its version number may lag the current edition after v1.
The revisions below are listed newest first; the ones promoted to an arXiv version are marked.

Each entry separates additions and corrections to the text from changes in the evidentiary status of a claim, since a claim moving from predicted or decompile-derived to measured is the change a returning reader most needs to see.

## v4 (December 25, 2026)

- Promoted to arXiv:2606.22283 v3.
- Added chapter 37, which builds a complete program for one convolution on the M1 family without the compiler. It gives the container layout, the 16-bank weight packing, the register program of the text section, the execution-time byte in the program header, and the kernel-name hash.
- Added chapter 38, which covers the same program on the M5 Pro and the register programs of operations other than a convolution.
- Corrected the task-descriptor version of the M1 in chapter 23 from `ZinAneTdHw_v10` to `ZinAneTdHw_v7`. The dimension-field listing now carries the version-7 struct offsets confirmed against the version-7 setters; the register-group table and relocation map were recorded under version 10 and are marked as not established for version 7.
- Corrected chapter 35: the number in `ZinAneTd<Nu>` is an internal architecture value that the compiler looks up from the container subtype, and is not the chip generation. The M5 Pro uses architecture value 19, with the patch width at `desc+0x248`, and not value 20. The chapter now gives the dispatch chain and the 21-entry subtype-to-architecture table.
- Corrected the generation-to-family labels in chapter 35. The per-generation patch-width table now identifies each descriptor generation through the subtype-to-architecture table and not the `ANEFamilyToMLIR` hardware-version map, so generation 8 is H15, generation 11 is H14, generation 17 is H16, and generation 20 is H18. The subtype-to-architecture table names the decompile-derived targets, and a note separates the three target numberings.
- Corrected chapter 25. The M1 descriptor is version 7, not version 5, and version 5 is a separate generation's builder with no M1 role. The version-7 descriptor supports sparse-binary packing through a bit at descriptor offset `0x2fc`, so the capability matrix no longer lists that encoder as unsupported, and the asymmetric-quantization assert is shared by the version-7 and version-10 builders. The multi-codebook and palette-width rows have not been rechecked against version 7.
- Corrected chapter 36: `SetCommonInFmt` writes a two-bit field at `this+0x48` for generation 5 and at `this+0x1dc` for the generation-7 descriptor the M1 builds.
- Refined the chapter 24 field provenance: `0x278`, `0x408`, and `0x410` are decompile-derived from the static initialization in v10.205.4, `0x1d8` rests on the M1 Pro live read, and no single structure holds the scalar limits at the offsets the chapter uses.
- Resolved internal contradictions that the text's own tables or a standard settle: the square root of negative zero returns positive zero where IEEE returns negative zero (chapter 3), the fp16 training drift is at the A17 generation (chapter 12), the efficiency advantage widens with depth while the speed ratio narrows (chapter 13), the engine runs at one fixed clock frequency and has seven throttle operating points (chapter 31), and a compiled network has three program representations of which two are materialized at load (chapter 2).
- Added the hardware-abstraction values read from the running compiler on the M1 Pro and the M5 Pro to chapter 24, a paragraph on the three numbers of a target to chapter 34, seven glossary entries, a table of open compiler items, and a provenance entry for the new results.
- Editorial pass over chapters 1 to 4, 7, 9 to 26, 31, 33 to 36, the introduction, the appendices and the back matter. Chained clauses were split into single-clause sentences, and clause-joining colons and semicolons, trailing appositives and figurative verbs were removed. Table rows, listings, figures, numbers and identifiers are unchanged outside the corrections above.
- Evidence: the architecture value of the M1 family is now measured, from a capture of the running serializer, and the M5 Pro container subtype is measured. The M5 Pro architecture value follows from that subtype and the decompile-derived table.

## v3 (October 14, 2026)

- Promoted to arXiv:2606.22283 v2.
- Corrected the fp16 saturation figures in chapter 3: on the elementwise-multiply path the true fp16 limit is 65504, not 65536, and the multiply-accumulate ceiling at 32768 is just above half the fp16 maximum, where the text had said exactly half.
- Corrected the convolution cost step in chapter 20, where 192 to 256 output channels is a 1.33-fold increase in arithmetic and had been given as 1.8-fold.
- Corrected the energy comparisons in chapter 13, which gave the ResNet-18 and twelve-layer-encoder results as multiples of energy rather than of energy efficiency and so inverted their sense against the same two figures in chapter 11.
- Corrected the double-multiply eligibility rule in chapter 36: the mode applies when the activation-float and kernel-float bits agree, which is when their exclusive-or is zero.
- Corrected the conv weight-gradient saturation entry in chapter 15, where 65504 divided by 16 is exact.
- Corrected the op-creation call order in section 12.6, which now passes the out-parameter first as the runtime header declares.
- Appendix C no longer directs readers to an unpublished research corpus. The tables too large to print are now described as held in the collected data and not reproduced here.
- Editorial pass over the whole guide: varied how tables, listings and figures are introduced, removed the chapter-summary restatements that the following paragraph repeated, cut prose that re-read the rows of an adjacent table, thinned repeated statements of a single measurement, and reduced the contrastive construction that had become the default emphasis throughout. Comma splices, dropped articles, inconsistent numeral style and one British spelling were repaired along the way.
- Rewrote the abstract and the opening of the introduction.
- Added a statement on the use of AI tools in preparing the guide.
- Evidence: no claim changed evidentiary status in this edition. Every measured, decompile-derived and predicted mark stands as it did in v2.

## v2 (June 24, 2026)

- Added section 35.11, a cross-generation comparison of the task-descriptor program. One convolution and one matmul are cross-compiled for the five base M-series targets, M1 through M5, from a single compiler build, and the codegen-revision stamp, the convolution op-config word, and the relocation-record stride are read per generation.
- Added a cross-source corroboration of the chapter 20 datapath geometry against Handley's patent-based architectural analysis, with the work added to the references.
- Evidence: the per-generation versioning of the task descriptor, given in chapter 23 as decompile-derived from the descriptor accessors, is now also confirmed against the emitted byte stream across M1 through M5.

## v1 (June 21, 2026)

- Initial public release, arXiv:2606.22283 v1.
