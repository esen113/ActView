# Troubleshooting

## Start with the smallest failing step

| Symptom | Check | Next action |
| --- | --- | --- |
| Browser replay stalls | Open [the trace](assets/kqapro-example.json) | Use the [hosted demo](https://esen113.github.io/ActView/#demo) or serve `docs/` over HTTP. Local `file://` access may block JSON requests. |
| `./actview demo` works but `--mini` reports a missing package | Run `which python3` | Activate the [CPU environment](installation.md#tiny-graph-on-cpu) in the same shell. |
| Edited graph fails at `Expand` | Inspect the categories printed after `Filter` | The sample policy expects the original schema. Start by changing the director's name on a copy, keeping the field and relation keys. |
| Missing benchmark files | Run `./actview check KQAPro --stage eval` | Verify [paths and filenames](evaluation.md). KQA Pro needs the extracted KB and validation file. |
| Model checksum mismatch | Compare the path printed by `./actview fetch CWQ` with [the pinned release](../scripts/releases.json) | Move the bad file aside and rerun fetch. Keep your trained adapter separate. |
| No CUDA devices | Run `nvidia-smi` and `./actview check` | Check the PyTorch CUDA build and pass `--gpus all` to Docker. [Hardware notes](hardware.md) |
| Synthesis needs a Git checkout | Run `git rev-parse HEAD` | Clone with Git. In Docker mount the checkout as shown in [installation](installation.md#docker). |
| Output exists or evaluation skips questions | Inspect `ACTVIEW_RUN` and `ACTVIEW_EVAL` | Select a fresh run directory for new work. Only reuse results for identical inputs. [Comparison protocol](reproduction.md#keep-comparisons-separate) |
| Paper and local scores differ | Compare the checkpoint, split, question IDs, starting information and metric | See [reproduction](reproduction.md). Report the full sample size and include unfinished cases. |

## Freebase

The CLI's environment check is offline. Run the [two connection probes](freebase.md#connect-actview)
to verify the actual server. They exercise different paths.

- **Source returns 403.** Use the [archived snapshot instructions](freebase.md#1-get-the-triples).
  A gzip integrity check should succeed before loading. HTML error pages can have a `.gz` filename.
- **Nothing queued.** Verify the server can read the absolute import path and
  that `DirsAllowed` and the `ld_dir` filename pattern match it. The server and client may
  see different directories, especially inside Docker.
- **HTTP works, ODBC fails.** Check `odbcinst -q -d -n Virtuoso`, the driver path,
  SQL port and user credentials. SQL usually listens on 1111. The HTTP port
  is usually 8890. An existing `FREEBASE_ODBC_DSN` takes precedence over host and port.
- **ODBC works, HTTP fails.** Check `FREEBASE_SPARQL_URL` and the query account's
  graph permissions. In a container, loopback points to the container itself.
  On Linux the client can use host networking for a server bound to host loopback.
- **Empty answers on every question.** Check the named graph IRI, the
  `http://rdf.freebase.com/ns/` namespace and loader errors. A healthy port
  alone says nothing about whether the triples were imported.
- **Server exits under load.** Inspect the service log, disk space, process
  memory cap and [buffer pool](hardware.md#freebase). Reduce concurrency before retrying.

## Reporting an issue

Include the Git commit, benchmark and split, adapter revision, failing command,
package versions and the smallest non-sensitive example you can share.
Remove credentials, private paths, raw logs and any restricted examples.
[Open an issue](https://github.com/esen113/ActView/issues).
