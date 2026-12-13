# data

Git tracks nothing in here except this file and `manifest.tsv`. Everything else
is fetched by `scripts/01_download_plsdb.py`, and `manifest.tsv` holds the url,
the download date, the size and a sha-256 of each file, so you can check whether
your copy is the one these results came off.

`raw/` is the downloads. `work/` is what the pipeline builds from them and can
be deleted whenever you like.

## what gets downloaded

PLSDB 2024_05_31_v2, from the figshare copy at
[10.6084/m9.figshare.27252609.v2](https://doi.org/10.6084/m9.figshare.27252609.v2).
The PLSDB site only offers one 3.4 GB bundle, which also carries blast and mash
files this pipeline never opens, so I take the files one at a time from figshare
and check each against the md5 figshare publishes.

| file | size | what it gives us |
| --- | --- | --- |
| `nuccore.csv` | 17.0 MB | the 72556 plasmid records, with length, gc, topology and completeness |
| `nucc_identical.csv` | 0.8 MB | the records PLSDB dropped as identical, and the host each was found in |
| `taxonomy.csv` | 2.4 MB | species, genus, family and order of the bacterium each plasmid came from |
| `biosample.csv` | 11.7 MB | the ecosystem tags and host taxid the one health sector is read off |
| `typing.csv` | 23.1 MB | MOB-typer output: mobility, replicon and relaxase types, backbone cluster |
| `typing_markers.csv` | 78.3 MB | where the oriT and relaxase hits sit on the plasmid, in base pairs |
| `plasmidfinder.csv` | 15.7 MB | replicon hits, which is where the replicon count comes from |
| `amr.tsv` | 38.0 MB | the amr genes AMRFinderPlus and RGI called |
| `plsdb_mashdb_sim.tsv` | 13.7 MB | pairs of plasmids within a mash distance of 0.00123693 |
| `ecopaths.csv` | 5 KB | the ecosystem names PLSDB uses, as a hierarchy |
| `assembly.csv` | 3.2 MB | assembly records, kept for reference |
| `biosample_attributes_plsdb.csv` | 13 KB | what each biosample attribute means |
| `PLSDB_README.md` | 12 KB | the PLSDB file documentation, saved under its own name |
| `sequences.fasta.bz2` | 2055.6 MB | every plasmid sequence, 7.4 GB once unpacked |

The sequence archive is never unpacked. Step 04 reads it as a stream and keeps
only the cohort, so the biggest file this pipeline writes is a few hundred MB.

The NCBI taxonomy snapshot of 2024-06-01 (136 MB,
`new_taxdump_2024-06-01.zip`) comes from the dated archive and not the current
release, because the current one changes every day and the dated one matches the
PLSDB release. It is read straight out of the zip, so the 400 MB
`rankedlineage.dmp` inside never lands on disk. I use it to tell a human host
from a farm animal from a plant, which is what the one health sectors rest on.

`raw/models/` is the defense-finder and casfinder models. defense-finder
installs them itself, and the versions that ran are in `../logs/versions.tsv`
and in `manifest.tsv`.
