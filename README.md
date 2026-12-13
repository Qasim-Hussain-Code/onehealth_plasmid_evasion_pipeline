# One Health plasmid evasion pipeline

Plasmids move between bacteria, and a new host will usually try to cut the incoming DNA. We ask whether what a plasmid does to survive that explains how widely it travels, across bacterial genera and across the human, animal and environmental sectors. We measure palindrome avoidance, anti defence genes and orphan methyltransferases on 3,998 plasmids from PLSDB 2024_05_31_v2, with whole backbone clusters held out of every training fold.

## Overview

The pipeline:
- downloads PLSDB, an NCBI taxonomy snapshot and the defense-finder models, every file checked against its published md5
- counts host range and One Health sectors on all 72,556 records, by MOB-suite backbone cluster
- picks one plasmid per near identical group, capped per cluster, for a cohort of 3,998
- measures palindrome avoidance with a markov correction, against dinucleotide shuffled controls
- calls 365,274 genes with pyrodigal, then runs defense-finder and antidefensefinder
- fits l2 logistic regression, calibrated boosted trees and tabpfn on the same rows and folds
- draws the figures, then asks three exploratory side questions in a step of its own

## Result

Palindrome avoidance is real and large. Over the 16 palindromes of 4 bp the mean is -0.2103 in log2 observed over expected, against -0.0240 for the same 500 plasmids shuffled so that every dinucleotide count is unchanged (Wilcoxon p 1.5e-76). At 6 bp it is -0.1843 against +0.0364 (p 1.6e-66).

It does not explain host range. With length, gc and mobility class held fixed, a cluster that spans two or more genera differs from a single genus one by -0.0016 at 4 bp (95 per cent interval -0.0116 to +0.0085, Holm p 0.88). At 6 bp it is -0.0058 (-0.0205 to +0.0089, Holm p 0.88).

The mechanistic features add little. The boosted trees reach 0.728 AUROC for broad host range against 0.708 for length, gc, mobility and replicon count alone, a gain of +0.020 (+0.010 to +0.031). Logistic regression gains +0.001 (-0.005 to +0.008). For AMR across sectors the features make it worse, by -0.031 (-0.056 to -0.006), and that target is no better than chance: 0.528, permutation p 0.12 over 1,000 runs. Broad host range clears it, at p 0.000999.

| model | broad host range | cross sector AMR | a random split adds | one 5 fold fit |
| --- | --- | --- | --- | --- |
| l2 logistic | 0.675 | 0.528 | +0.007 and +0.033 | under 1 s |
| boosted trees | 0.728 | 0.561 | +0.028 and +0.083 | 6 s and 30 s |
| tabpfn 2.2.1 | 0.730 | 0.548 | +0.031 and +0.129 | 157 s and 124 s |

AUROC on the mechanistic features, whole clusters held out. A random split flatters every family, and the foundation model most. Replicon families held out are harder again, 0.647 and 0.513 for the boosted trees. Tabpfn does not hold up better on clusters it has never seen: it matches the boosted trees at +0.001 (-0.008 to +0.010) and loses on the other target.

Two controls say where this can be trusted. The shuffled sequences show the avoidance is no artefact of composition. The length audit says the opposite of the gene counts: 19 of 20 feature and target pairs follow plasmid length more closely than the label, the anti defence count at Spearman 0.449 against 0.054. Treat the small gain as length related.

![palindrome avoidance by host range, and the same measure on the dinucleotide shuffled sequences](figures/fig1_palindrome_avoidance_by_host_range.png)

Tabpfn runs one cpu pass per fit, each training fold cut to 2,000 rows at a fixed seed, recorded in `logs/tabpfn_settings.json`.

## Secondary exploratory findings

Mobility class is the clearest, with length and gc residualised out, clusters kept intact, and p values corrected within this question only. Conjugative plasmids carry more anti defence than non-mobilizable ones: Cliff's delta +0.294 per 1,000 CDS (Kruskal-Wallis 136.5, Holm p 7.0e-29) and +0.224 on anti-RM genes (73.4, p 2.9e-15). They also avoid 6 bp palindromes more, +0.190 (89.7, p 9.5e-19). Orphan methyltransferases, which have no reason to track conjugation, show nothing: +0.040 (4.5, p 0.64).

Plasmids carrying AMR genes carry more anti defence once length, gc and mobility are adjusted for, +0.452 genes (+0.349 to +0.555, Holm p 1.4e-16), while their palindrome avoidance is no different, -0.008 at 4 bp (-0.019 to +0.004, p 0.70). Carrying an anti restriction gene goes with avoiding palindromes more, not less: -0.0352 at 4 bp (-0.0509 to -0.0195, Holm p 8.5e-05) and +0.0356 in the fraction avoided (p 2.8e-08). Both of those mean more avoidance, so the two look layered rather than traded against each other.

| target, whole clusters held out | length and gc | palindromes | anti defence | everything |
| --- | --- | --- | --- | --- |
| carries an anti-RM gene | 0.877 | 0.765 | 0.830 | 0.903 |
| carries AMR genes | 0.736 | 0.678 | 0.668 | 0.760 |
| is conjugative | 0.849 | 0.790 | 0.801 | 0.894 |

Length and gc alone is the strongest single predictor of all three, the same warning the primary length audit gives. The evasion features add +0.026, +0.024 and +0.045 on top of it, and never more. On one row per backbone cluster, 2,400 of them, 11 of 12 comparisons still stand.

![mobility class, amr carriage, the anti restriction reversal and the cross validation](figures/fig07_secondary_exploratory.png)

The five tables are `results/gate0_*.tsv`, written by `scripts/09_gate0_exploratory.py`, which only reads what the primary analysis produced.

## Data

| dataset | what is used | source |
| --- | --- | --- |
| PLSDB 2024_05_31_v2 | 72,556 records for the labels, 3,998 sequences for the features | figshare 10.6084/m9.figshare.27252609.v2 |
| NCBI taxonomy | the 2024-06-01 snapshot, to tell a human host from an animal or a plant | NCBI taxdump archive |
| defense-finder models 3.1.0 and CasFinder | 1,887 hmm profiles | github.com/mdmparis/defense-finder-models |

The url, date, size and a sha-256 of all 17 entries are in `data/manifest.tsv`. Host range is counted on the backbone cluster and not the near identical group: of the 50,632 near identical groups, 45,071 hold a single plasmid, and a group of one can never be seen in two genera.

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
- about 3.5 GB of free disk, 2.75 GB of it for the downloads
- internet for the install and the download

HMMER is the only part of defense-finder that is not python and has no windows build, so the hmmsearch calls go to pyhmmer, which carries the same hmmer3 code, inside one process rather than once per profile. Everything else is defense-finder's own and untouched. `logs/hmmsearch_backend.txt` records which ran.

## Usage

```bash
git clone https://github.com/Qasim-Hussain-Code/onehealth_plasmid_evasion_pipeline.git
cd onehealth_plasmid_evasion_pipeline
bash run_all.sh --threads 4
```

- on our laptop, a 16 core windows machine with 16 GB of memory, the download took 5 min 34 s, the sequences 12 min 34 s, the palindromes 7 min 30 s, defense-finder 54 min 49 s and the models 27 min 7 s, so under two hours in all
- every step writes its time, peak memory and disk to `logs/runtime.tsv` and `logs/disk_usage.tsv`
- `bash run_all.sh --smoke 50` runs the whole thing on 50 plasmids, which is how to check it before the real run
- `--from 05` starts at a step, `--no-tabpfn` drops the slow model, `--help` lists the rest
- `python scripts/09_gate0_exploratory.py` runs the exploratory step alone, in about a minute

## Output

| folder | what is in it |
| --- | --- |
| `results/` | every model metric, the bootstrap intervals, the permutation nulls, the four control tables, the folds, the shap values, the calibration curves and the five `gate0_` tables |
| `figures/` | the seven figures, as png and pdf |
| `logs/` | time, memory and disk per step, the tool versions and the tabpfn settings |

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
