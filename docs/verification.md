# Computational verification

The original computational archive used Python 3.12.14, NumPy 2.3.5, SciPy 1.17.0 and Matplotlib 3.10.8. The release preparation removed the manuscript, research companion, document build tools and the LaTeX summary generator. The model implementation and unit tests are unchanged; the numerical pipeline retains the same calculations, parameters, seeds and figure generation.

The cleaned pipeline was executed from its own directory using Python 3.13.5 and the same pinned numerical library versions. The full default run completed with 18 passing tests and one million synthetic episodes. All eleven generated CSV files, `summary.json` and `verification.json` were byte-for-byte identical to those in the original archive. All four exact baseline probabilities fell within their corresponding 95% Wilson simulation intervals. All six figure pairs were regenerated successfully; figure bytes were not compared. The release retains the new run manifest and test log.

The random generator is NumPy Generator (PCG64), with baseline seeds 1729, 2718, 31415, 57721 and 65537 and an offset of 1000003 for the second model. The recorded results contain no external or human data. The original and cleaned runs use the same model code and test suite. The manifest hashes identify the source files used in the cleaned run, while the release checksum file covers the distributed files.

This is a computational reproduction check, not an independent peer review or a guarantee of identical results across arbitrary environments. Direct dependencies are pinned; transitive dependencies and system libraries are not fully locked.
