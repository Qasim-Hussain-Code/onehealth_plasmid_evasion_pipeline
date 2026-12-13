# One Health plasmid evasion pipeline

A reproducible benchmark that asks whether the way a plasmid evades host defences explains how many bacterial genera it reaches, and whether it turns up in more than one One Health sector. It measures palindrome avoidance, anti defence genes and orphan methyltransferases on 3,998 plasmids from PLSDB 2024_05_31_v2, under cross validation that keeps whole plasmid clusters out of the training set.

## Overview

The pipeline:
- downloads PLSDB, an NCBI taxonomy snapshot and the defense-finder models, checking every file against its published md5
- counts host range and One Health sectors on all 72,556 records, by MOB-suite backbone cluster
- picks one plasmid per near identical group and caps each cluster, for a cohort of 3,998
- measures palindrome avoidance with a markov correction, against dinucleotide shuffled controls
- calls 365,274 genes with pyrodigal, then runs defense-finder with the antidefensefinder models
- fits l2 logistic regression, calibrated boosted trees and tabpfn on the same rows and folds
- draws the figures, then asks three exploratory side questions in a step of their own

## Result

Palindrome avoidance is real and large. Over the 16 palindromes of 4 bp the cohort mean is -0.2103 in log2 observed over expected, against -0.0240 for the same plasmids shuffled so that every dinucleotide count is unchanged, a gap of -0.1863 (Wilcoxon p 1.5e-76). For the 64 palindromes of 6 bp it is -0.1843 against +0.0364, a gap of -0.2207 (p 1.6e-66).

It does not explain host range. Length, gc and mobility class are held fixed. A backbone cluster that spans two or more genera then differs from a single genus one by -0.0016 at 4 bp, with a 95 per cent interval of -0.0116 to +0.0085 and a Holm p of 0.88. At 6 bp it is -0.0058 (-0.0205 to +0.0089, Holm p 0.88).

The mechanistic features add little. With whole backbone clusters held out, the boosted trees reach 0.728 AUROC for broad host range, against 0.708 for length, gc, mobility and replicon count alone, a gain of +0.020 (+0.010 to +0.031). For logistic regression it is +0.001 (-0.005 to +0.008). For AMR across sectors the features make it worse, by -0.031 (-0.056 to -0.006), and that target is no better than chance: AUROC 0.528, permutation p 0.12 over 1,000 runs. Broad host range is, at p 0.000999.

A random split flatters all of this, and it flatters the tabular foundation model most. Holding out replicon families instead is harder again: 0.647 and 0.513 for the boosted trees.

| model | broad host range | cross sector AMR | a random split adds | one 5 fold fit |
| --- | --- | --- | --- | --- |
| l2 logistic | 0.675 | 0.528 | +0.007 and +0.033 | under 1 s |
| boosted trees | 0.728 | 0.561 | +0.028 and +0.083 | 6 s and 30 s |
| tabpfn 2.2.1 | 0.730 | 0.548 | +0.031 and +0.129 | 157 s and 124 s |

AUROC on the mechanistic features, whole clusters held out. The foundation model does not hold up better on clusters it has not seen: it matches the boosted trees on broad host range, by +0.001 (-0.008 to +0.010), and is worse on the other target.

Two controls say where this can be trusted. The shuffled sequences show the avoidance is not a composition artefact. The length audit says the opposite for the gene counts. There, 19 of 20 feature and target pairs track plasmid length more closely than the label, and the anti defence count follows log length at Spearman 0.449 against 0.054 for the label. Treat the small gain as length related until shown otherwise.

![AUROC of each model under cluster disjoint folds, the gain from the mechanistic features, and what a random split would add](figures/fig4_benchmark_auroc_and_leakage.png)

Every number above is in `results/`, one table per claim. On a cpu tabpfn runs one pass per fit and each training fold is cut to 2,000 rows with a fixed seed, recorded fold by fold in `logs/tabpfn_settings.json`.

## Secondary exploratory findings

Everything above is the primary analysis and nothing below changes it. These
three questions were asked after it was in, they are not corrected against each
other, and the broad host range result stays a null. They are here because they
survived the same length, gc and cluster controls.

The clearest is mobility class. With length and gc residualised out and whole
backbone clusters kept intact, conjugative plasmids carry more anti defence
than non-mobilizable ones and avoid palindromes more.

| measure | conjugative against non-mobilizable | Kruskal-Wallis across all three | Holm p |
| --- | --- | --- | --- |
| anti defence per 1,000 CDS | +0.294 | 136.5 | 7.0e-29 |
| anti defence count | +0.285 | 135.5 | 1.1e-28 |
| anti-RM count | +0.224 | 73.4 | 2.9e-15 |
| pal6 fraction avoided | +0.190 | 89.7 | 9.5e-19 |
| orphan methyltransferases | +0.040 | 4.5 | 0.64 |

The first column is Cliff's delta on the residuals. The last row is the control
that makes the rest worth reading: orphan methyltransferases, which have no
reason to track conjugation, show nothing.

Plasmids carrying AMR genes carry more anti defence, and that holds after
length, gc and mobility class are all adjusted for: +0.452 genes (+0.349 to
+0.555, Holm p 1.4e-16), +3.857 per 1,000 CDS (+2.459 to +5.254, p 9.5e-07) and
+0.185 anti-RM genes (+0.131 to +0.239, p 3.6e-10). Their palindrome avoidance
is not different: -0.008 in mean log2 O/E at 4 bp (-0.019 to +0.004, p 0.70).

Carrying an anti restriction gene goes with avoiding palindromes more, not
less. All four measures agree, length and gc held fixed and errors clustered:
-0.0352 in mean log2 O/E at 4 bp (-0.0509 to -0.0195, Holm p 8.5e-05) and
+0.0356 in the fraction avoided (+0.0238 to +0.0473, p 2.8e-08). Lower ratios
and higher fractions both mean more avoidance, so the two strategies are
layered rather than traded off: the plasmids carrying active anti restriction
are the ones whose sequence has also been purged of sites.

| target, whole clusters held out | length and gc | palindromes | anti defence | everything |
| --- | --- | --- | --- | --- |
| carries an anti-RM gene | 0.877 | 0.765 | 0.830 | 0.903 |
| carries AMR genes | 0.736 | 0.678 | 0.668 | 0.760 |
| is conjugative | 0.849 | 0.790 | 0.801 | 0.894 |

Length and gc alone is the strongest single predictor of all three, which is
the same warning the primary length audit gives. The evasion features add a
little on top of it every time, by +0.026, +0.024 and +0.045, and never more
than that. Repeating the tests on one row per backbone cluster, 2,400 of them,
leaves 11 of 12 comparisons standing.

![mobility class, amr carriage, the anti restriction reversal and the cross validation](figures/fig07_secondary_exploratory.png)

The five tables behind this section are `results/gate0_*.tsv`, from
`scripts/09_gate0_exploratory.py`, which reads but never rewrites what the
primary analysis produced.

## Data

| dataset | what is used | source |
| --- | --- | --- |
| PLSDB 2024_05_31_v2 | 72,556 plasmid records for the labels, 3,998 sequences for the features | figshare 10.6084/m9.figshare.27252609.v2 |
| NCBI taxonomy | the 2024-06-01 snapshot, to tell a human host from an animal or a plant | NCBI taxdump archive |
| defense-finder models 3.1.0 and CasFinder | 1,887 hmm profiles | github.com/mdmparis/defense-finder-models |

The url, date, size and a sha-256 of all 17 entries are in `data/manifest.tsv`. Host range and the sectors are counted on the backbone cluster, not the near identical group: of the 50,632 near identical groups, 45,071 hold one plasmid, and a group of one can never be seen in two genera.

## Directory structure

```text
onehealth_plasmid_evasion_pipeline/
  scripts/     the steps 00 to 09, the shared helpers and the hmmsearch stand in
  tests/       the unit tests
  results/     the tables behind every number
  figures/     the seven figures, as png and pdf at 300 dpi
  logs/        time, peak memory, disk and the tool versions
  data/        not tracked, see data/README.md
  run_all.sh   runs every step in order
```

## Requirements

- conda or mamba, and python 3.11, on windows, linux or macos
- about 4 GB of free disk, 2.75 GB of it for the downloads
- internet for the install and the download

HMMER has no windows build, and it is the only part of defense-finder that is not python. The hmmsearch calls are answered by pyhmmer, which carries the same hmmer3 code, inside one process so the protein file is read once rather than once per profile. The models, the cutoffs, the coverage rules and the way systems are assembled are defense-finder's own and are untouched. `--spawn-hmmsearch` runs one hmmsearch program per profile instead, and `logs/hmmsearch_backend.txt` records which ran.

## Usage

```bash
git clone https://github.com/Qasim-Hussain-Code/onehealth_plasmid_evasion_pipeline.git
cd onehealth_plasmid_evasion_pipeline
bash run_all.sh --threads 4
```

- on our laptop, a 16 core windows machine with 16 GB of memory, the download took 5 min 34 s, the sequences 12 min 34 s, the palindromes 7 min 30 s, defense-finder 54 min 49 s and the models 27 min 7 s at 643 MB
- the time, peak memory and disk of each step are in `logs/runtime.tsv` and `logs/disk_usage.tsv`
- `bash run_all.sh --smoke 50` runs it all on 50 plasmids first, to check before the real run
- `--from 05` starts at a step, `--help` lists every option, and `--no-tabpfn` leaves out the slow model
- `python scripts/09_gate0_exploratory.py` runs the exploratory step on its own, in about a minute

## Output

| folder | what is in it |
| --- | --- |
| `results/` | the metrics for every model, target, feature set and split, the bootstrap intervals, the permutation nulls, the four control tables, the folds, the shap values, the calibration curves and the five `gate0_` tables |
| `figures/` | the seven figures, as png and pdf |
| `logs/` | time, peak memory and disk per step, the tool versions and the tabpfn settings |

## Limitations

- 20,243 of the 72,556 records have no sector, because PLSDB has no biosample for them
- 1,774 cohort plasmids carry a cross sector label and 1,503 are positive, so that target is small and lopsided
- the anti defence and methyltransferase counts rise with plasmid length faster than they track either label
- a cluster nobody sequenced twice cannot be scored for host range at all
- all of it is observational, nothing here shows that avoiding a palindrome is what lets a plasmid cross into a new genus

## Citation

- Tesson F, Herve A, Mordret E, et al. Systematic and quantitative view of the antiviral arsenal of prokaryotes. Nature Communications 2022;13:2561. doi:10.1038/s41467-022-30269-9
- Tesson F, Planel R, Egorov A, et al. A comprehensive resource for exploring antiphage defense: DefenseFinder webservice, wiki and databases. Peer Community Journal 2024;4:e91. doi:10.24072/pcjournal.470
- Abby SS, Neron B, Menager H, Touchon M, Rocha EPC. MacSyFinder: a program to mine genomes for molecular systems with an application to CRISPR-Cas systems. PLOS ONE 2014;9(10):e110726. doi:10.1371/journal.pone.0110726
- Schmartz GP, Hartung A, Hirsch P, et al. PLSDB: advancing a comprehensive database of bacterial plasmids. Nucleic Acids Research 2022;50(D1):D273-D278. doi:10.1093/nar/gkab1111
- Larralde M. Pyrodigal: Python bindings and interface to Prodigal. Journal of Open Source Software 2022;7(72):4296. doi:10.21105/joss.04296
- Larralde M, Zeller G. PyHMMER: a Python library binding to HMMER for efficient sequence analysis. Bioinformatics 2023;39(5):btad214. doi:10.1093/bioinformatics/btad214
- Robertson J, Nash JHE. MOB-suite: software tools for clustering, reconstruction and typing of plasmids from draft assemblies. Microbial Genomics 2018;4(8):e000206. doi:10.1099/mgen.0.000206
- Ondov BD, Treangen TJ, Melsted P, et al. Mash: fast genome and metagenome distance estimation using MinHash. Genome Biology 2016;17:132. doi:10.1186/s13059-016-0997-x
- Hollmann N, Muller S, Purucker L, et al. Accurate predictions on small data with a tabular foundation model. Nature 2025;637:319-326. doi:10.1038/s41586-024-08328-6
- Gelfand MS, Koonin EV. Avoidance of palindromic words in bacterial and archaeal genomes: a close connection with restriction enzymes. Nucleic Acids Research 1997;25(12):2430-2439. doi:10.1093/nar/25.12.2430

## Licence

The code is under the MIT licence, see `LICENSE`. PLSDB is released under CC BY 4.0, the NCBI taxonomy is public domain, and the defense-finder models carry their own licence in `data/raw/models`. The version of every installed tool is in `logs/versions.tsv`.
