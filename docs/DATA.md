# Data

## Source

The Consumer Complaint Database of the US Consumer Financial Protection Bureau (CFPB). Only complaints with a consumer narrative are used.

Narratives were removed from the live database in September 2026 ([release notes](https://cfpb.github.io/api/ccdb/release-notes.html)). They remain available as zip files in the [narratives archive](https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/), which covers complaints received from 1 December 2011 to 14 August 2026. This project uses the 17 files from September 2023 onwards (file numbers 5 to 21).

## Terms

Checked on 23 December 2026.

- The [database page](https://www.consumerfinance.gov/data-research/consumer-complaints/) says: "All complaint data we publish is freely available for anyone to use, analyze, and build on."
- The CFPB [legal notices](https://www.consumerfinance.gov/privacy/website-privacy-policy/) say that information created by the CFPB is in the public domain. They do not mention complaint narratives, which consumers wrote, so this project does not call the narratives public domain.
- The archive page states no separate licence.
- The database is not a statistical sample of consumers' experiences. The CFPB publishes narratives without information that directly identifies the writer.

## What is in this repository

No narratives. `splits.json` holds complaint ids only. `results/*/predictions.jsonl` holds ids and labels only. Every example complaint in the code, tests, prompts and web page is invented.

## Rebuilding the splits

Put the zip files in a folder outside the repository, then:

```bash
python -m ticket_triage.data export --raw <zip folder> --out <output folder>
```
