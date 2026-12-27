# Provenance and permissions

The portable replay and its checksums are in [replay](replay). The v1.2.0 journal supplement packages these files with SHA-256
`dbf4c3ce8254739dc8485d62f516af28137929cad3e1b89a2e714f3438bf5b18`. The [provider replay archive](replay/evidence/Provider_Replay_Fresh_Review_2026-12-12.zip) matches the frozen source snapshot. Use the [provider manifest](software/data/manifests/source_files.json) to identify and check the three separately acquired input files.

| Input | Provider |
| --- | --- |
| Guan61 workbook, version 6 | [Figshare](https://doi.org/10.6084/m9.figshare.29323547.v6) |
| WWEIA-FCID 2005–10 recipe data | [FoodRisk provider downloads](https://fcid.foodrisk.org/dbc/) |
| dataFIELD v1.0 workbook | [University of Michigan](https://css.umich.edu/page/datafield) |

The raw provider files are acquired from their original providers. The paired recipe index and factor table used in the replay are regenerated locally. The [symbolic replay protocol](replay/evidence/symbolic/panel-protocol.md) identifies separately acquired upstream tools and versions.

The project MIT [license](LICENSE) covers the software and accompanying documentation subject to that notice. The recorded experiments, upstream data and works retain their applicable notices and terms. The bundled proof example uses constructed inputs. The archived results measure the manuscript's declared conditions and replay scope.

The historical study supplies simulated outcomes under sequential pair indices. It omits provider recipe codes, masses, factors, and ingredient identities. Obtain the inputs separately under provider terms. See the [study guide](replay/START_HERE.md) for the two amendments and the original design.
