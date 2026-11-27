# Streaming inference

`SHRFDecoder.prefill(ids, states=None, chunk_size=None, valid_mask=None)`
processes a prompt whose shape is `[batch, time]`. It returns the last valid
logits for each row and a `RecurrentCache`. Pass the cache in subsequent calls
to continue the stream. `chunk_size` defaults to the model context setting.
For image prefills, pass pixels on the initial call. The returned logits
correspond to text positions.

| API | Behavior |
|---|---|
| `model(ids, cache, valid_mask=mask, return_last_logits=True)` | Returns the last valid logits within this input for each row. Rows with no valid token return zero logits. |
| `model(ids, cache, valid_mask=mask, logits_to_keep=k)` | Returns up to the final `k` valid logits per row, in causal order. Rows with fewer tokens are left-filled with zeros to the common tensor width. |
| `model.prefill(ids, cache, valid_mask=mask)` | Carries each row's last valid logits across chunks, even if that row finishes before the final chunk. |
| `model.state_bytes(batch_size)` | Estimates recurrent tensors, including moment origins and local history. Weights, scratch memory and SQLite are measured separately. |
| `model.new_cache(batch_size, max_total_bytes=limit)` | Checks the aggregate limit before allocating the cache. A single optional `tape` can be assigned to `archive_layer`. |
| `cache.fork()` | Returns an independent cache with its own stream identity, tensor state and visible archive prefix. |
| `cache.reorder(indices)` | Replaces the cache's batch rows in place and assigns a new stream identity. Repeated indices produce independent rows with matching archive prefixes. |

`valid_mask` pauses the clock, the previous-key chain, the local mixer and
archive writes for an invalid position. A zero `write_weight` suppresses its
moment update while still consuming a valid token. Interleaved valid tokens
are compacted to the start of each row in causal order. The memory and local
mixer return their outputs in the original input order. With right padding,
the shared valid prefix can be scanned together without rearranging tokens.

## Save and resume

```python
import torch

logits, cache = model.prefill(prompt_ids)
torch.save(model.snapshot_stream(cache), "stream.pt")

# Load the original model weights into the decoder before restoring its cache.
payload = torch.load("stream.pt", map_location="cpu", weights_only=True)
cache = model.restore_stream(payload)
logits, cache = model.prefill(next_ids, cache)
```

The stream checkpoint contains only tensors and primitive metadata. One
SHA-256 digest binds it to the model weights and configuration. A second
digest checks the saved recurrent tensors for corruption. Older snapshots
remain loadable and report `checksum_verified: false`. The same model can
be reconstructed in another process and on
another supported device. Preserve dtype and precision settings when closely
matching outputs matters. The serialized payload covers tensor-only caches.
For archive-backed caches, see [archive checkpoint modes](HARDENING.md).

```shell
python -m shrf.inspect_snapshot stream.pt
```

The installed `shrf-inspect-snapshot` command accepts the same arguments.
The command checks the snapshot structure and any stored checksum without
loading model weights. Its JSON output includes the logical positions of all
batch rows, the number of blocks and the bytes used by the saved tensors.
`restore_stream` also verifies compatibility with the loaded model and checks
the shapes and values of its recurrent state.

If a Python or SQLite exception interrupts a recurrent update, the decoder
restores the affected tensor rows and SQLite writes for that call. This
includes a failure in a later block and a failure after one or more chunks.
Non-finite hidden states and local history also trigger rollback when
`logits_to_keep=0`.
Caller-open SQLite transactions are rejected for these updates. Direct
archive queries and record operations use their SQLite transaction API.
Each caller should own its cache, and a SQLite-backed stream uses one archive
per decoder call. Process crashes and concurrent mutation of the same cache
require external coordination.

Branching streams archive rows into a separate in-memory database and copies
only positions earlier than each row's token count. A live reference archive
may contain a later continuation. Forking an older state excludes those future
rows so the branch can accept a different continuation at the same positions.

## Capacity controls

`SHRFConfig(sketch_budget=k)` allocates sketches for at most `k` initial
leaves per tree. The first `k` leaves receive slots. An archive and a call
to `consolidate(state, budget=k)` allow you to reassign slots based on
observed residual mass. `sketch_budget=0` keeps the affine heap. The base
heap and leaf map still scale with tree depth. The Rust backend accepts full
sketch capacity or sketch budget zero.

`EpisodicTier(capacity=1024, revisions_per_key=4)` is a separate exact
key-value memory. The optional revision cap retains up to four revisions per
key. Each write reports removed revisions as `WriteResult.pruned`, and
retained occurrence numbers stay stable. The decoder's forest uses its own
moment-based read path. Applications decide which facts to persist in the
episodic store.
