# Freebase on a single machine

CWQ, WebQSP and GrailQA need a running Freebase graph. KQA Pro and the
[tiny local graph](installation.md#tiny-graph-on-cpu) do not. For an existing
Virtuoso service, skip to [Connect ActView](#connect-actview).

These steps target Linux, Bash and Virtuoso Open Source 7. Keep the server
on a private machine. The example binds both ports to loopback and uses a new
directory owned by the current user. Never point it at an existing database.
Read the [storage budget](hardware.md#freebase) before downloading a snapshot.

## 1. Get the triples

The [Google Freebase dump page](https://developers.google.com/freebase/index)
describes the UTF-8 N-Triples export and its attribution terms. Select **Freebase
Triples**. The deleted-triples file and the Wikidata mapping serve different purposes.

If Google's historical link returns HTTP 403, the [Internet Archive copy](https://archive.org/details/freebase-rdf-latest)
provides a dated alternative. The following commands check the archive's listed
file size and digest, test the gzip stream and record a local SHA-256. Keep that
digest alongside your results. Two files named `latest` can contain different snapshots.

```bash
set -euo pipefail
export FB_HOME="$HOME/actview-freebase"
mkdir -p "$FB_HOME"
cd "$FB_HOME"
curl -fL --retry 4 -C - -o freebase-rdf-latest.gz \
  https://archive.org/download/freebase-rdf-latest/freebase-rdf-latest.gz
test "$(stat -c %s freebase-rdf-latest.gz)" = 31305093084
echo 'd1950f3c966932358a79a02cd1d56ae3165b26f4  freebase-rdf-latest.gz' | sha1sum -c -
gzip -t freebase-rdf-latest.gz
sha256sum freebase-rdf-latest.gz > source.sha256
```

Keep the original file. GNU `split` can stream whole lines into smaller gzip
files so the loader can track progress by file. This avoids writing the full
decompressed dump. Use an empty staging directory. Only import after the pipeline
succeeds. To change the batch size, adjust the line count.

```bash
cd "$FB_HOME"
set -eo pipefail
mkdir parts
gzip -dc freebase-rdf-latest.gz | split -l 5000000 -d -a 5 \
  --filter='gzip -1 > "$FILE.nt.gz"' - parts/part-
find parts -name '*.nt.gz' | wc -l
```

## 2. Start a private server

On Ubuntu 24.04 install the server binaries and ODBC driver. This guide uses
a foreground process so it can run independently of any system service.
Confirm that your chosen SQL and HTTP ports are free first.

```bash
sudo apt-get update
sudo apt-get install -y virtuoso-opensource-7-bin virtuoso-opensource-7-common \
  unixodbc odbcinst libvirtodbc0
ss -ltn | grep -E ':(1111|8890) ' || true
```

Use a simple path without commas. If either port is busy, choose a free port
and use it consistently below. The example starts with a modest buffer pool
for validation. For a dedicated full import, size the buffers **before** the
load using the [memory guide](hardware.md#freebase).

```bash
set -eu
cd "$FB_HOME"
mkdir db
cd db
cat > virtuoso.ini <<INI
[Database]
DatabaseFile = graph.db
TransactionFile = graph.trx
ErrorLogFile = graph.log
LockFile = graph.lck
[TemporaryDatabase]
DatabaseFile = scratch.db
TransactionFile = scratch.trx
[Parameters]
ServerPort = 127.0.0.1:1111
DirsAllowed = ., $FB_HOME/parts
NumberOfBuffers = 20000
MaxDirtyBuffers = 12000
MaxCheckpointRemap = 1000
[HTTPServer]
ServerPort = 127.0.0.1:8890
ServerRoot = .
[SPARQL]
ResultSetMaxRows = 100000
INI
virtuoso-t +foreground +configfile virtuoso.ini
```

Keep this terminal open. For future starts, run the last command in the same
`db/` directory. Wait for both servers to report that they are online.
Run the remaining commands from another terminal.

## 3. Load into one named graph

Connect locally with `isql-vt 127.0.0.1:1111 dba`. A fresh upstream instance
typically starts with the password `dba`. Use the installation's credentials
and change the initial administrative password on first use. Restrict the
import directory to the service account. This example assumes a dedicated
empty loader queue. The loader can consume other pending jobs on a shared instance.

Replace `/absolute/path/to/parts` with the output of
`realpath "$HOME/actview-freebase/parts"`. Run these statements in the SQL shell.
The graph IRI must match the one you use for evaluation.

```sql
ld_dir('/absolute/path/to/parts', 'part-%.nt.gz', 'http://freebase.com');
select ll_state, count(*) from DB.DBA.load_list group by ll_state;
rdf_loader_run();
checkpoint;
select ll_state, count(*) from DB.DBA.load_list group by ll_state;
select top 10 ll_file, ll_error from DB.DBA.load_list where ll_error is not null;
```

Compare the queue count to the number of chunks on disk. State 0 means
queued, 1 means loading and 2 means processed. Check the error column even
when every row is in state 2. Inspect `db/graph.log` for parser failures.
An interrupted import needs an inspection of the existing queue before
any retry. Preserve the database and queue together.

See OpenLink's [file registration](https://docs.openlinksw.com/virtuoso/fn_ld_dir/)
and [bulk loader](https://docs.openlinksw.com/virtuoso/fn_rdf_loader_run/) references.

## 4. Register the ODBC driver

The ActView container includes the client. For a native installation, activate
the project environment, install the Python binding and inspect the driver.
The package path varies by distribution. Only register the entry if it is missing.

```bash
python -m pip install pyodbc
if ! odbcinst -q -d -n Virtuoso >/dev/null 2>&1; then
  driver="$(dpkg -L libvirtodbc0 | grep '/virtodbc\.so$')"
  test -f "$driver"
  entry="$(mktemp)"
  printf '[Virtuoso]\nDriver=%s\n' "$driver" > "$entry"
  sudo odbcinst -i -d -f "$entry"
  unlink "$entry"
fi
odbcinst -q -d -n Virtuoso
```

## Connect ActView

From the repository root, configure the SPARQL HTTP endpoint and SQL port
separately. For a shared service, ask the administrator for a read-only query
account. Only synthesis needs local read access to the database file to identify
the snapshot. The loader should be idle when you record its identity.

```bash
export FREEBASE_SPARQL_URL='http://127.0.0.1:8890/sparql?default-graph-uri=http://freebase.com'
export FREEBASE_SQL_HOST=127.0.0.1 FREEBASE_SQL_PORT=1111
export FREEBASE_SNAPSHOT_PATH="$HOME/actview-freebase/db/graph.db"
read -rp 'Virtuoso user: ' FREEBASE_DBA_USER
read -rsp 'Virtuoso password: ' FREEBASE_DBA_PASSWORD
echo
export FREEBASE_DBA_USER FREEBASE_DBA_PASSWORD
```

Use the same client as the graph executor for a read-only lookup. The two
paths may return different entities because the query has no sort order.
Both should show a Freebase resource. If you chose a different graph IRI,
update the query as well as the endpoint.

```bash
python - <<'PY'
from tot.agent.fb_graph_funcs import FBGraphFuncs

kg = FBGraphFuncs()
query = """SELECT ?s WHERE {
  GRAPH <http://freebase.com> {
    ?s <http://rdf.freebase.com/ns/type.object.name> ?name .
  }
} LIMIT 1"""
rows = kg.sparql_rows_http(query)
assert rows, "No names returned by HTTP"
print("HTTP", rows[0][0])
# A direct ODBC call keeps the HTTP fallback from masking a driver problem.
row = kg._conn.cursor().execute("SPARQL " + query).fetchone()
assert row, "No names returned by ODBC"
print("ODBC", row[0])
PY
```

A returned name confirms reachability and namespace. It cannot establish
that all chunks loaded. Confirm the loader checks above, then run
[one question](evaluation.md#evaluate-a-released-adapter) against a prepared
benchmark. For example, use `./actview eval CWQ --pretrained --sample-size 1`.
See [troubleshooting](troubleshooting.md) for empty graph and driver errors.

The import, checkpoint and both query paths were tested on an isolated
Virtuoso 7.2.5 instance with a tiny compressed fixture. The full archive was
not rebuilt for this release.
