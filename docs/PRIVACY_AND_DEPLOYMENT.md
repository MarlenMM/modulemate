# Local data and provider boundaries

ModuleMate is a single-user local study application.
It has no account, password, session token, sign-in or registration flow. Anyone
who can access this local app shares the same workspace. Its checked-in server
configuration binds to `127.0.0.1`; public/shared hosting is outside its scope.

The SQLite database stores courses, extracted text, passages, local vectors,
conversation, cards, reviews, study tasks, planner events and their supporting
excerpts. Uploaded original files are discarded
after extraction. Data files have private filesystem permissions and are ignored
by Git. They are not encrypted by ModuleMate. JSON exports contain study content;
keep them private. Deleting a document removes its passages/vectors/linked cards
and linked events, and clears that course's chat, which may contain paraphrases of the source.

Planner extraction uses only selected material from the active course. It does
not access a calendar account. Local inference stays local; an explicitly enabled
provider receives the selected candidate text and draft/source review payloads.
Saved events and edits remain in the local database. Calendar files contain event
descriptions and locations; including source excerpts is optional and off by
default. Changing courses resets this option. A Google add-event link contains the chosen event details in its URL and
sends them to Google only when the user opens it. Import/export is a snapshot,
not ongoing synchronization. Removing a local event does not delete a previously
imported event from an external calendar.

OCR runs locally through Apple Vision or an installed Tesseract engine. PDF
rendering, image normalization and recognition use bounded request-local buffers;
original images are discarded after import. Only the extracted text and reading
notices are saved. No cloud vision endpoint receives uploaded pictures. A hosted
conversational provider, if explicitly enabled, can receive selected OCR text
under the same provider boundary as native document text.

Local model setup explicitly downloads public weights. Inference uses local files,
disables Hub networking/telemetry in the generative worker, and loads no custom
remote model code. The worker is bounded, serializes requests and discards its
prompt cache after each call. Text is not retained in a global conversation cache.
Only the database retains saved conversation.

A user's hosted provider is separate: select **Use my API**, enter a model and
your own key, allow selected study content to be sent, and connect in the sidebar.
The connection check sends only a synthetic prompt, with no study material.
It receives questions, bounded selected passages, recent turns, drafts and review
requests only while that engine is selected. Keys remain in the browser session's
server memory, never in SQLite, exports, `.env`, disk caches or global model
caches. The password input draft is removed after a successful connection.
Changing providers clears unsubmitted keys and consent. New browser sessions do
not inherit another session's API key. **Disconnect and forget key** closes the
HTTP pool and releases the backend's credential reference; closing a tab alone
can leave its disconnected Streamlit session alive briefly.
The app ignores the old `MODULEMATE_AI_*` provider environment settings and does
not fall back to SDK/environment credentials. Requests require HTTPS outside
loopback, do not follow redirects and do not inherit environment HTTP proxies.
Errors shown or stored by the app contain no raw provider responses or exception
details. There is no silent network fallback when the local generator fails.

This remains a single-user local workspace: separating API credentials by session
does not add accounts or isolate the shared study database. Provider data handling
and billing are governed by the user's selected API account.

Legacy account databases are backed up before the schema 3 upgrade. All previous
accounts' courses become accessible in this one workspace, retaining their IDs
and dependent content. Password/session tables are removed from the active schema.
Backups preserve the old database and therefore can contain old credential hashes;
keep those local. Clearing the active workspace does not erase backups or exports.

Document and course selection still constrain retrieval and model context. Changing
filters excludes earlier turns that relied on unselected documents. The [release check](../scripts/check_release.py) blocks known runtime paths,
database and model extensions, and selected credential and home-directory
patterns. The `--history` option checks content reachable from
HEAD and local tags, including deleted files. These checks cannot identify
every private file or secret, inspect third-party copies or remove old data.
Review changes before publishing.

The app treats source text as data. It grants no permissions and never executes
notebook code. Citation checks and model review reduce some errors but
are not guarantees of factual correctness or resistance to every adversarial input.
