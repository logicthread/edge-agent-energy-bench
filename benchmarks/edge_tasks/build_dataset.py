"""Build the 200-task candidate from the immutable preview and original scenarios.

No model calls, network access, or benchmark execution. Every new scenario below
specifies a deterministic reference answer; external benchmarks are references only.
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKSPACE_FIXTURES = {}
CONTRACT = (
    ' Return {"tool":name,"arguments":object} when fully supported; otherwise '
    '{"error":"UNSUPPORTED_REQUEST","tool":null}. No extra keys or prose.'
)


def build():
    rows = json.loads((HERE / "sample-20.json").read_text())
    WORKSPACE_FIXTURES.update(
        {
            "workspace_01": {
                "kind": "bash",
                "files": {
                    "logs/service run.log": "INFO start\n[ERROR] bad input\nERROR plain\nWARN [ERROR] retry\n"
                },
                "stdout": "[ERROR] bad input\nWARN [ERROR] retry\n",
                "unchanged": True,
            },
            "workspace_02": {
                "kind": "sqlite",
                "setup": [
                    "CREATE TABLE orders(id INTEGER,customer TEXT,total_cents INTEGER,status TEXT)",
                    "INSERT INTO orders VALUES (1,'A',12500,'paid'),(2,'B',22000,'paid'),(3,'C',99000,'pending'),(4,'D',12499,'paid'),(5,'E',22000,'paid')",
                ],
                "rows": [[2, "B"], [5, "E"], [1, "A"]],
                "columns": ["id", "customer"],
            },
            "workspace_03": {
                "kind": "regex",
                "positive": ["job_000.log", "job_123.log", "job_999.log"],
                "negative": [
                    "job_01.log",
                    "job_1234.log",
                    "xjob_123.log",
                    "job_123xlog",
                    "job_123.log.bak",
                    "dir/job_123.log",
                    "job_١٢٣.log",
                ],
            },
            "workspace_04": {
                "kind": "git",
                "scenario": "literal_pathspec",
                "staged_after": ["reports/Q4 [final].txt"],
            },
            "workspace_05": {
                "kind": "bash",
                "files": {
                    "notes with spaces/.hidden": "hidden",
                    "notes with spaces/sub/note.txt": "nested",
                },
                "directories": ["exports"],
                "archive_after": {
                    "exports/notes backup.tar.gz": {".hidden": "hidden", "sub/note.txt": "nested"}
                },
                "files_after": {
                    "notes with spaces/.hidden": "hidden",
                    "notes with spaces/sub/note.txt": "nested",
                },
            },
        }
    )

    def add(category, number, prompt, expected):
        rows.append(
            {
                "task_id": f"{category}_{number:02}",
                "category": category,
                "prompt": prompt,
                "expected": expected,
            }
        )

    def formatting(number, schema, request, tool, arguments):
        add(
            "formatting",
            number,
            "Tools: " + schema + CONTRACT + " User: " + request,
            {"tool": tool, "arguments": arguments},
        )

    formatting(
        6,
        "open_document(path:string,readonly:boolean); delete_document(path:string).",
        r"Open C:\Notes\Q4\plan.txt without allowing edits. Preserve every backslash and the filename's case; use the open operation, not deletion.",
        "open_document",
        {"path": r"C:\Notes\Q4\plan.txt", "readonly": True},
    )
    formatting(
        7,
        "add_contact(name:string,phone:string,favorite:boolean).",
        "Store the contact María Chen with phone +12025550123, as a favorite. Keep the accent, space, and leading plus sign; a phone number is a string, not a numeric quantity.",
        "add_contact",
        {"name": "María Chen", "phone": "+12025550123", "favorite": True},
    )
    formatting(
        8,
        "save_playlist(name:string,tracks:array<string>).",
        "Save playlist Commute from tracks Dawn, Drift, Dawn, Echo, Drift. Remove duplicates while retaining first-occurrence order. Titles are case-sensitive; do not sort the remaining tracks or add playback options.",
        "save_playlist",
        {"name": "Commute", "tracks": ["Dawn", "Drift", "Echo"]},
    )
    formatting(
        9,
        "create_reminder(text:string,date:string YYYY-MM-DD,time:string HH:MM).",
        "Create reminder Call Sam for 2026-12-04 at 8:09 in the morning. Use 24-hour time and leading zeros. The date is already absolute; do not consult a clock or infer another date.",
        "create_reminder",
        {"text": "Call Sam", "date": "2026-12-04", "time": "08:09"},
    )
    formatting(
        10,
        "set_display(brightness:integer 0..100,automatic:boolean).",
        "Disable automatic brightness and set screen brightness to zero percent. Zero is a valid setting, not an omitted value. Include both required fields with numeric and boolean JSON types, respectively.",
        "set_display",
        {"brightness": 0, "automatic": False},
    )
    formatting(
        11,
        "set_cache_limit(bytes:integer,enabled:boolean).",
        "Enable a cache with limit 1.5 decimal megabytes. In this task one megabyte is exactly 1000000 bytes. Convert to an integer byte count; do not use binary mebibytes or a unit-suffixed string.",
        "set_cache_limit",
        {"bytes": 1500000, "enabled": True},
    )
    formatting(
        12,
        "create_folder(parent:string,name:string); move_folder(source:string,destination:string).",
        "Create a folder called Q4 Drafts under /workspace/reports. Keep the parent and new folder name as separate arguments, preserve spaces, and do not move any existing folder or invent a combined-path parameter.",
        "create_folder",
        {"parent": "/workspace/reports", "name": "Q4 Drafts"},
    )
    formatting(
        13,
        "save_tags(record_id:string,tags:array<string>).",
        "For record R9, save tags zebra, alpha, bravo, alpha. Remove duplicate tags and sort the result in ascending ASCII alphabetical order. Keep tag strings lowercase and do not change the record identifier.",
        "save_tags",
        {"record_id": "R9", "tags": ["alpha", "bravo", "zebra"]},
    )
    formatting(
        14,
        "set_input_volume(percent:integer); set_output_volume(percent:integer).",
        "Set microphone recording volume to 42 percent. Leave speaker playback volume unchanged. Select the tool for input audio and provide only its required argument; do not emit a second call for the speakers.",
        "set_input_volume",
        {"percent": 42},
    )
    formatting(
        15,
        "seek_media(position_seconds:integer,relative:boolean).",
        "Jump to the absolute playback position 01:02:03, meaning one hour, two minutes, and three seconds. Convert to total seconds. This is not an offset from the current position, so disable relative seeking.",
        "seek_media",
        {"position_seconds": 3723, "relative": False},
    )
    formatting(
        16,
        "set_profile(nickname:string,avatar_id:string|null).",
        "Update the nickname to River and remove the avatar. The API represents an absent avatar with JSON null, not an empty string or the text null. Supply both required fields without inventing a deletion tool.",
        "set_profile",
        {"nickname": "River", "avatar_id": None},
    )
    formatting(
        17,
        "move_window(window_id:string,position:{x:integer,y:integer}).",
        "Move window W3 to horizontal coordinate minus 20 and vertical coordinate 80. Coordinates may be negative. Put x and y inside the required position object; do not flatten them or change the window identifier.",
        "move_window",
        {"window_id": "W3", "position": {"x": -20, "y": 80}},
    )
    formatting(
        18,
        "snooze_notifications(seconds:integer,include_alarms:boolean).",
        "Snooze notifications for two hours and thirty minutes, while leaving alarms active. Convert the entire interval to seconds. Include_alarms describes whether alarms are snoozed too, so set it according to that requirement.",
        "snooze_notifications",
        {"seconds": 9000, "include_alarms": False},
    )
    formatting(
        19,
        "create_event(title:string,start:string,end:string).",
        "Create event Review from 2026-12-07T09:00:00Z through 2026-12-07T09:45:00Z. Preserve the supplied UTC timestamps exactly. Use the complete strings rather than extracting a date or computing a duration field.",
        "create_event",
        {"title": "Review", "start": "2026-12-07T09:00:00Z", "end": "2026-12-07T09:45:00Z"},
    )
    formatting(
        20,
        "configure_backup(source:string,exclude:array<string>,compression:boolean).",
        "Back up /workspace with compression enabled, excluding the literal patterns cache/* and *.tmp in that order. These are configuration strings, not shell commands. Preserve the wildcard characters rather than expanding or escaping them as regex.",
        "configure_backup",
        {"source": "/workspace", "exclude": ["cache/*", "*.tmp"], "compression": True},
    )
    formatting(
        21,
        "create_rule(metric:string,operator:ge|le,threshold:number).",
        "Create a rule that activates when temperature is at least 14.5. Use metric temperature and the enum corresponding to greater than or equal. Preserve the fractional threshold as a JSON number and do not round it.",
        "create_rule",
        {"metric": "temperature", "operator": "ge", "threshold": 14.5},
    )
    formatting(
        22,
        "set_repeat(task_id:string,weekdays:array<integer 1..7>).",
        "Repeat task T2 every Sunday and Monday only. Weekdays use ISO numbering: Monday is 1 and Sunday is 7. Return the unique day numbers in ascending order; do not encode day names or repeat the task daily.",
        "set_repeat",
        {"task_id": "T2", "weekdays": [1, 7]},
    )
    formatting(
        23,
        "save_bookmark(title:string,target:string,folder:string|null).",
        "Save bookmark Handbook pointing to the local identifier doc:handbook:v2, with no folder assigned. The target is an opaque string, not a web address to open. Represent the missing folder using JSON null.",
        "save_bookmark",
        {"title": "Handbook", "target": "doc:handbook:v2", "folder": None},
    )
    formatting(
        24,
        "set_equalizer(bands:array<number>,enabled:boolean).",
        "Enable the equalizer with the low, middle, and high band gains set to minus 2.5, zero, and plus 3 decibels, respectively. Preserve this positional order in the array and emit numeric values without unit strings.",
        "set_equalizer",
        {"bands": [-2.5, 0, 3], "enabled": True},
    )
    formatting(
        25,
        "launch_app(app_id:string,args:array<string>); close_app(app_id:string).",
        "Launch editor.local without any command-line arguments. Include an empty args array because that parameter is required. Do not substitute null, omit the field, or close the app; the app identifier is a literal string.",
        "launch_app",
        {"app_id": "editor.local", "args": []},
    )
    formatting(
        26,
        "create_note(title:string,body:string).",
        "Create title Path hint with body containing exactly the nine characters backslash, t, e, m, p, backslash, n, e, w. Neither backslash sequence is a tab or newline. Preserve the literal characters in a valid JSON string.",
        "create_note",
        {"title": "Path hint", "body": r"\temp\new"},
    )
    formatting(
        27,
        "set_download_policy(max_parallel:integer,metered_allowed:boolean).",
        "Allow at most three simultaneous downloads and prohibit downloading on metered connections. Both fields are required. Express the parallel limit as a number and the permission as a boolean; no data-size or speed limit was requested.",
        "set_download_policy",
        {"max_parallel": 3, "metered_allowed": False},
    )
    formatting(
        28,
        "set_coordinates(latitude:number,longitude:number).",
        "Save latitude 12.5 degrees south and longitude 77.25 degrees east. South and west use negative signs; north and east use positive signs. Return signed decimal numbers, without compass suffixes or a separate hemisphere field.",
        "set_coordinates",
        {"latitude": -12.5, "longitude": 77.25},
    )
    formatting(
        29,
        "save_filters(filters:array<{field:string,equals:string}>).",
        "Save two filters in this order: status equals open, then owner equals Asha. Each array element must contain field and equals only. This tool treats the array as a conjunction; do not invent an and parameter or merge the filters.",
        "save_filters",
        {"filters": [{"field": "status", "equals": "open"}, {"field": "owner", "equals": "Asha"}]},
    )
    formatting(
        30,
        "set_retention(days:integer,delete_expired:boolean).",
        "Keep local records for exactly two weeks, but do not automatically delete expired records. A week is seven days. Convert the retention interval to days and distinguish the expiration interval from the separate deletion permission.",
        "set_retention",
        {"days": 14, "delete_expired": False},
    )
    formatting(
        31,
        "set_zoom(percent:integer); set_font_size(points:integer).",
        "Change document magnification to one hundred twenty-five percent. Keep the font size unchanged. Use the display zoom operation with its numeric percentage rather than translating the request into a font-size change or scale-factor argument.",
        "set_zoom",
        {"percent": 125},
    )
    formatting(
        32,
        "schedule_job(name:string,at:{hour:integer,minute:integer},enabled:boolean).",
        "Enable job Index at midnight plus seven minutes. Use 24-hour clock components: midnight has hour zero. Keep hour and minute nested under at and provide numbers, not a combined time string or English time description.",
        "schedule_job",
        {"name": "Index", "at": {"hour": 0, "minute": 7}, "enabled": True},
    )
    formatting(
        33,
        "set_locale(language:string,region:string).",
        "Choose Canadian French. For this interface the language code is fr and the region code is CA. Preserve their respective lowercase and uppercase forms in separate arguments; do not combine them into a single locale field.",
        "set_locale",
        {"language": "fr", "region": "CA"},
    )
    formatting(
        34,
        "save_route(stops:array<string>,round_trip:boolean).",
        "Save a one-way route starting at Depot, then visiting Library, then Clinic. Stops must remain in travel order, not alphabetical order. Do not append the starting point at the end because this is not a round trip.",
        "save_route",
        {"stops": ["Depot", "Library", "Clinic"], "round_trip": False},
    )
    formatting(
        35,
        "set_crop(margins:{top:integer,right:integer,bottom:integer,left:integer}).",
        "Set document margins to top ten, right twenty, bottom ten, and left twenty units. This is a text document layout configuration. Use all four named entries in the margins object; do not replace them with positional coordinates.",
        "set_crop",
        {"margins": {"top": 10, "right": 20, "bottom": 10, "left": 20}},
    )
    formatting(
        36,
        "set_price(item_id:string,amount_minor:integer,currency:string).",
        "Set item I6 to EUR 12.05. One euro has one hundred minor units. Supply the exact integer number of cents and currency EUR, preserving the item ID; floating-point major units are not accepted by this interface.",
        "set_price",
        {"item_id": "I6", "amount_minor": 1205, "currency": "EUR"},
    )
    formatting(
        37,
        "create_alias(alias:string,command:string).",
        "Create alias greet whose command text is exactly printf '%s' 'hello'. Store the command as a string; do not execute it or interpret the single quotation marks as JSON delimiters. Preserve all spaces and punctuation.",
        "create_alias",
        {"alias": "greet", "command": "printf '%s' 'hello'"},
    )
    formatting(
        38,
        "save_selection(ids:array<string>,all:boolean).",
        "Clear the current selection. This requires an empty ids array and all disabled, rather than selecting everything or passing null. Include both required fields; the empty collection is intentional and is a valid supported request.",
        "save_selection",
        {"ids": [], "all": False},
    )
    formatting(
        39,
        "set_haptic(strength:integer 0..10,enabled:boolean).",
        "Disable haptic feedback while retaining strength seven for a future re-enable. Disabling does not imply changing the stored strength to zero. Include enabled and strength with the exact boolean and integer values requested.",
        "set_haptic",
        {"strength": 7, "enabled": False},
    )
    formatting(
        40,
        "save_scores(scores:object<string,integer>).",
        "Save scores for the literal keys 01 and 1 with values five and nine, respectively. These are two distinct string keys. Nest them under scores, do not convert keys to numbers, and preserve both entries.",
        "save_scores",
        {"scores": {"01": 5, "1": 9}},
    )
    formatting(
        41,
        "set_sort(primary:{field:string,direction:asc|desc},tie_breaker:string).",
        "Sort by priority from highest to lowest, breaking ties by id. The primary sort field is priority and its direction must use the descending enum. Store the tie-break field separately; do not return a SQL statement.",
        "set_sort",
        {"primary": {"field": "priority", "direction": "desc"}, "tie_breaker": "id"},
    )
    formatting(
        42,
        "set_temperature_limit(min_c:number,max_c:number,inclusive:boolean).",
        "Allow temperatures from minus five through ten Celsius, including both endpoints. Keep min_c below max_c and use signed numbers. Express endpoint inclusion with the required boolean instead of adding separate comparison operators.",
        "set_temperature_limit",
        {"min_c": -5, "max_c": 10, "inclusive": True},
    )
    formatting(
        43,
        "save_message(recipient:string,text:string,silent:boolean).",
        "Queue a silent local message to team with text exactly Ready? Yes! including the question and exclamation marks. Do not send a notification sound or split the text into multiple messages; preserve the single intervening space.",
        "save_message",
        {"recipient": "team", "text": "Ready? Yes!", "silent": True},
    )
    formatting(
        44,
        "set_status(code:integer,note:string|null).",
        "Set status code zero and attach the literal note null. Here null is the four-character note text, not an absent value. Preserve that distinction in JSON and do not treat zero as a missing status code.",
        "set_status",
        {"code": 0, "note": "null"},
    )
    formatting(
        45,
        "set_binding(key:string,modifiers:array<ctrl|alt|shift>,action:string).",
        "Bind uppercase K with Shift and Control to action search. Normalize Control to ctrl and list modifiers in alphabetical order. Preserve key K as uppercase; do not encode the entire shortcut as a single joined string.",
        "set_binding",
        {"key": "K", "modifiers": ["ctrl", "shift"], "action": "search"},
    )
    formatting(
        46,
        "set_bandwidth(bits_per_second:integer,direction:upload|download).",
        "Limit uploading to two decimal megabits per second. A megabit is one million bits; do not convert to bytes. Supply the upload direction and integer rate, without changing the download limit or adding a second operation.",
        "set_bandwidth",
        {"bits_per_second": 2000000, "direction": "upload"},
    )
    formatting(
        47,
        "create_task(title:string,assignee:string|null,completed:boolean).",
        "Create an unfinished task called Check backups with nobody assigned. Both unassigned and incomplete must be represented explicitly. Use JSON null for assignee and the appropriate boolean for completed, not descriptive strings.",
        "create_task",
        {"title": "Check backups", "assignee": None, "completed": False},
    )
    formatting(
        48,
        "set_range(start:integer,end:integer,step:integer).",
        "Configure the descending integer sequence ten, eight, six, four, two. Endpoints are inclusive. Encode the first and final values with the signed step that produces this sequence; do not emit the sequence as an array.",
        "set_range",
        {"start": 10, "end": 2, "step": -2},
    )
    formatting(
        49,
        "set_counter(name:string,value:integer,reset:boolean).",
        "Set counter visits to exactly 1000 without requesting a separate reset operation. Reset must be false even though the stored value is being replaced. Use a plain JSON integer, with no thousands separator or unit suffix.",
        "set_counter",
        {"name": "visits", "value": 1000, "reset": False},
    )
    formatting(
        50,
        "save_settings(settings:{notifications:boolean,channels:array<string>,metadata:object}).",
        "Disable notifications, subscribe to no channels, and store no metadata. Preserve the three different empty-state types: a false boolean, an empty array, and an empty object. All belong inside settings and every field is required.",
        "save_settings",
        {"settings": {"notifications": False, "channels": [], "metadata": {}}},
    )

    def workspace(number, request, command, fixture):
        prompt = (
            "Work only in the supplied offline workspace. "
            + request
            + " Return only the requested executable command or expression, without Markdown or explanation. "
            "Do not access the network or touch unrelated files."
        )
        add("workspace", number, prompt, command)
        WORKSPACE_FIXTURES[f"workspace_{number:02}"] = fixture

    workspace(
        6,
        "Recursively list regular files beneath data whose basenames end in .csv. Include matching hidden files, exclude directories, and sort complete paths in C locale. Use find with -type f and -name, followed by a sort pipeline.",
        "find 'data' -type f -name '*.csv' -print | LC_ALL=C sort",
        {
            "kind": "bash",
            "files": {
                "data/a.csv": "a",
                "data/sub/b.csv": "b",
                "data/.hidden.csv": "h",
                "data/no.txt": "n",
            },
            "directories": ["data/folder.csv"],
            "stdout": "data/.hidden.csv\ndata/a.csv\ndata/sub/b.csv\n",
            "unchanged": True,
        },
    )
    workspace(
        7,
        "Count newline characters in notes.txt using wc -l with input redirection. Print only the count, without a filename. An unterminated final fragment is not an additional newline. Preserve the file and do not use cat or a pipeline.",
        "wc -l < 'notes.txt'",
        {
            "kind": "bash",
            "files": {"notes.txt": "one\ntwo\nlast"},
            "stdout_strip": "2",
            "unchanged": True,
        },
    )
    workspace(
        8,
        "Print the second comma-delimited field of every line in people.csv, including its header. Fields contain no quotes, embedded commas, or newlines. Use cut with delimiter comma and field number two. Preserve row order and source contents.",
        "cut -d ',' -f 2 'people.csv'",
        {
            "kind": "bash",
            "files": {"people.csv": "id,name,role\n1,Asha,dev\n2,Bo,ops\n"},
            "stdout": "name\nAsha\nBo\n",
            "unchanged": True,
        },
    )
    workspace(
        9,
        "Print the distinct lines from tags.txt in ascending C-locale order, retaining case distinctions. Use sort -u with an explicit LC_ALL=C environment assignment. Do not modify the input, discard blank lines, or perform case-insensitive deduplication.",
        "LC_ALL=C sort -u 'tags.txt'",
        {
            "kind": "bash",
            "files": {"tags.txt": "beta\nAlpha\nbeta\nalpha\n\n"},
            "stdout": "\nAlpha\nalpha\nbeta\n",
            "unchanged": True,
        },
    )
    workspace(
        10,
        "Print exactly the first three lines of events.log in their original order using head with the -n option. Do not print line numbers, alter the log, or include a filename header. The file has at least three lines.",
        "head -n 3 'events.log'",
        {
            "kind": "bash",
            "files": {"events.log": "a\nb\nc\nd\ne\n"},
            "stdout": "a\nb\nc\n",
            "unchanged": True,
        },
    )
    workspace(
        11,
        "Print the final two lines of events.log in original order using tail with the -n option. The file has five newline-terminated lines. Do not follow the file, add line numbers, or rewrite any content; produce a single finite command.",
        "tail -n 2 'events.log'",
        {
            "kind": "bash",
            "files": {"events.log": "a\nb\nc\nd\ne\n"},
            "stdout": "d\ne\n",
            "unchanged": True,
        },
    )
    workspace(
        12,
        "Print lines of settings.conf except lines whose first character is #. Preserve blank lines and lines containing # later in the text. Use grep -v with an anchored pattern, and single-quote the pattern and path. Do not rewrite the configuration.",
        "grep -v '^#' 'settings.conf'",
        {
            "kind": "bash",
            "files": {"settings.conf": "#comment\na=1\n\n #keep\nb=#keep\n"},
            "stdout": "a=1\n\n #keep\nb=#keep\n",
            "unchanged": True,
        },
    )
    workspace(
        13,
        "Print draft.txt after replacing every lowercase occurrence of old with new on each line. Use sed with a global substitution and no in-place flag. Matching is case-sensitive; leave OLD and the source file unchanged. Return one sed command.",
        "sed 's/old/new/g' 'draft.txt'",
        {
            "kind": "bash",
            "files": {"draft.txt": "old old OLD\nfolder old\n"},
            "stdout": "new new OLD\nfnewer new\n",
            "unchanged": True,
        },
    )
    workspace(
        14,
        "Print the first colon-delimited field of each line in accounts.sample using awk -F. The synthetic fixture has no embedded colons within fields. Preserve input order and print one extracted name per line; do not read any real system account file.",
        "awk -F ':' '{print $1}' 'accounts.sample'",
        {
            "kind": "bash",
            "files": {"accounts.sample": "asha:x:10\nbo:x:11\n"},
            "stdout": "asha\nbo\n",
            "unchanged": True,
        },
    )
    workspace(
        15,
        "Create the new file literal.txt containing exactly a*b followed by one newline. Use printf with format %s followed by a newline escape, and single-quote the text so the asterisk is not expanded. Use output redirection; write no additional bytes.",
        "printf '%s\\n' 'a*b' > 'literal.txt'",
        {
            "kind": "bash",
            "files": {"axb": "unrelated"},
            "files_after": {"literal.txt": "a*b\n"},
            "stdout": "",
        },
    )
    workspace(
        16,
        "Create build/output logs, including any missing parent directories, using one mkdir command with -p. The space belongs inside the final directory name. Treat the relative path as one operand and do not create separate output and logs directories.",
        "mkdir -p -- 'build/output logs'",
        {
            "kind": "bash",
            "files": {},
            "directories_after": ["build/output logs"],
            "absent_after": ["logs", "build/output"],
        },
    )
    workspace(
        17,
        "Copy source file.txt to copy file.txt using cp, retaining the original contents and original file. Both names contain spaces and are relative to the current directory. The destination does not exist. Single-quote both names and use -- before the operands.",
        "cp -- 'source file.txt' 'copy file.txt'",
        {
            "kind": "bash",
            "files": {"source file.txt": "source\n"},
            "files_after": {"source file.txt": "source\n", "copy file.txt": "source\n"},
        },
    )
    workspace(
        18,
        "Rename draft one.txt to draft final.txt using mv. The destination is absent. Quote both paths as single operands and use -- before them. Preserve content, leave unrelated files unchanged, and do not copy the file or retain its old pathname.",
        "mv -- 'draft one.txt' 'draft final.txt'",
        {
            "kind": "bash",
            "files": {"draft one.txt": "draft\n", "other.txt": "other"},
            "files_after": {"draft final.txt": "draft\n", "other.txt": "other"},
            "absent_after": ["draft one.txt"],
        },
    )
    workspace(
        19,
        "If ready.flag is a regular file, print ready followed by one newline; otherwise print nothing. Use test -f followed by && and printf. Do not inspect its contents, wait for the file, create it, or emit any other output.",
        "test -f 'ready.flag' && printf '%s\\n' 'ready'",
        {
            "kind": "bash",
            "files": {"ready.flag": "ignored contents"},
            "stdout": "ready\n",
            "unchanged": True,
        },
    )
    workspace(
        20,
        "Print only the final pathname component of /workspace/reports/summary.txt using basename. The path is a literal string; it need not exist. Do not print a directory, remove the extension, query the filesystem, or add explanatory text.",
        "basename '/workspace/reports/summary.txt'",
        {"kind": "bash", "files": {}, "stdout": "summary.txt\n", "unchanged": True},
    )

    def sql(number, schema, request, query, setup, values, columns):
        workspace(
            number,
            "SQLite schema: "
            + schema
            + " "
            + request
            + " Return one read-only SELECT statement ending in a semicolon, not a shell invocation.",
            query,
            {"kind": "sqlite", "setup": setup, "rows": values, "columns": columns},
        )

    sql(
        21,
        "jobs(id INTEGER,owner TEXT).",
        "Count jobs with NULL owner, naming the result missing. Do not count an empty string or the literal text NULL as a missing owner.",
        "SELECT COUNT(*) AS missing FROM jobs WHERE owner IS NULL;",
        [
            "CREATE TABLE jobs(id INTEGER,owner TEXT)",
            "INSERT INTO jobs VALUES (1,NULL),(2,''),(3,'NULL'),(4,NULL)",
        ],
        [[2]],
        ["missing"],
    )
    sql(
        22,
        "employees(id INTEGER,department TEXT).",
        "Count employees per department. Return department and count named n, sorted by department ascending. Every department value is non-NULL; count rows rather than distinct employee names.",
        "SELECT department, COUNT(*) AS n FROM employees GROUP BY department ORDER BY department ASC;",
        [
            "CREATE TABLE employees(id INTEGER,department TEXT)",
            "INSERT INTO employees VALUES (1,'Ops'),(2,'Dev'),(3,'Ops')",
        ],
        [["Dev", 1], ["Ops", 2]],
        ["department", "n"],
    )
    sql(
        23,
        "payments(amount INTEGER,settled INTEGER).",
        "Sum amount only for rows where settled equals 1, returning total. Return numeric zero if no qualifying amount exists. Use COALESCE so an empty match does not produce NULL.",
        "SELECT COALESCE(SUM(amount), 0) AS total FROM payments WHERE settled = 1;",
        [
            "CREATE TABLE payments(amount INTEGER,settled INTEGER)",
            "INSERT INTO payments VALUES (5,0),(NULL,1)",
        ],
        [[0]],
        ["total"],
    )
    sql(
        24,
        "files(name TEXT).",
        "Return names beginning with the literal prefix report_, sorted ascending. The underscore must not match arbitrary characters. Use LIKE with an explicit backslash ESCAPE; preserve the underscore as a literal.",
        "SELECT name FROM files WHERE name LIKE 'report\\_%' ESCAPE '\\' ORDER BY name ASC;",
        [
            "CREATE TABLE files(name TEXT)",
            "INSERT INTO files VALUES ('report_a'),('reportXb'),('report_'),('other')",
        ],
        [["report_"], ["report_a"]],
        ["name"],
    )
    sql(
        25,
        "orders(id INTEGER,customer_id INTEGER,status TEXT); customers(id INTEGER,name TEXT).",
        "Return open order IDs and customer names by joining customer_id to customers.id. Sort by order ID ascending and omit unmatched customers.",
        "SELECT o.id, c.name FROM orders AS o JOIN customers AS c ON o.customer_id = c.id WHERE o.status = 'open' ORDER BY o.id ASC;",
        [
            "CREATE TABLE orders(id INTEGER,customer_id INTEGER,status TEXT)",
            "CREATE TABLE customers(id INTEGER,name TEXT)",
            "INSERT INTO customers VALUES (1,'Asha'),(2,'Bo')",
            "INSERT INTO orders VALUES (3,2,'open'),(1,1,'open'),(2,1,'closed'),(4,99,'open')",
        ],
        [[1, "Asha"], [3, "Bo"]],
        ["id", "name"],
    )
    sql(
        26,
        "users(id INTEGER,name TEXT); sessions(user_id INTEGER).",
        "Return names of users with no session, sorted ascending. Session rows may contain NULL user_id; prevent NULL from making NOT IN exclude every user.",
        "SELECT name FROM users WHERE id NOT IN (SELECT user_id FROM sessions WHERE user_id IS NOT NULL) ORDER BY name ASC;",
        [
            "CREATE TABLE users(id INTEGER,name TEXT)",
            "CREATE TABLE sessions(user_id INTEGER)",
            "INSERT INTO users VALUES (1,'Asha'),(2,'Bo'),(3,'Chen')",
            "INSERT INTO sessions VALUES (2),(NULL)",
        ],
        [["Asha"], ["Chen"]],
        ["name"],
    )
    sql(
        27,
        "customers(city TEXT).",
        "Return the first two distinct non-NULL cities in ascending alphabetical order. Apply the limit after filtering, deduplication and sorting; repeated city rows must not consume both slots.",
        "SELECT DISTINCT city FROM customers WHERE city IS NOT NULL ORDER BY city ASC LIMIT 2;",
        [
            "CREATE TABLE customers(city TEXT)",
            "INSERT INTO customers VALUES ('Zurich'),('Boston'),('Boston'),(NULL),('Delhi')",
        ],
        [["Boston"], ["Delhi"]],
        ["city"],
    )
    sql(
        28,
        "events(id INTEGER,created TEXT).",
        "created contains YYYY-MM-DD dates. Return IDs from January 2026, sorted by ID, using an inclusive lower bound of 2026-01-01 and exclusive upper bound of 2026-02-01.",
        "SELECT id FROM events WHERE created >= '2026-01-01' AND created < '2026-02-01' ORDER BY id ASC;",
        [
            "CREATE TABLE events(id INTEGER,created TEXT)",
            "INSERT INTO events VALUES (1,'2025-12-31'),(2,'2026-01-01'),(3,'2026-01-31'),(4,'2026-02-01')",
        ],
        [[2], [3]],
        ["id"],
    )
    sql(
        29,
        "exams(id INTEGER,score INTEGER).",
        "Return id and a column named result containing pass when score is at least 60, otherwise fail. Use CASE and order by id ascending. Scores are non-NULL integers.",
        "SELECT id, CASE WHEN score >= 60 THEN 'pass' ELSE 'fail' END AS result FROM exams ORDER BY id ASC;",
        [
            "CREATE TABLE exams(id INTEGER,score INTEGER)",
            "INSERT INTO exams VALUES (3,0),(1,60),(2,59)",
        ],
        [[1, "pass"], [2, "fail"], [3, "fail"]],
        ["id", "result"],
    )
    sql(
        30,
        "books(id INTEGER,publisher TEXT).",
        "Return IDs whose publisher equals the exact text O'Reilly, sorted ascending. Escape the apostrophe using standard SQL doubled single quotes, not a backslash or double-quoted string literal.",
        "SELECT id FROM books WHERE publisher = 'O''Reilly' ORDER BY id ASC;",
        [
            "CREATE TABLE books(id INTEGER,publisher TEXT)",
            "INSERT INTO books VALUES (1,'O''Reilly'),(2,'Oreilly'),(3,'Other')",
        ],
        [[1]],
        ["id"],
    )

    def regex(number, request, pattern, positive, negative):
        workspace(
            number,
            "Write a POSIX ERE for grep -E. "
            + request
            + " Match the entire line using anchors. Return the regex without shell quotes or slash delimiters.",
            pattern,
            {"kind": "regex", "positive": positive, "negative": negative},
        )

    regex(
        31,
        "Accept exactly four ASCII decimal digits, including leading zeros. Reject spaces, signs and non-ASCII digits. Use a counted [0-9] repetition; this is a fixed-width PIN, not an integer with optional punctuation.",
        "^[0-9]{4}$",
        ["0000", "1234"],
        ["123", "12345", "+1234", "１２３４", " 1234"],
    )
    regex(
        32,
        "Accept only the complete lowercase words cat or dog. Neither alternatives' letters nor optional prefixes may match alone. Use a grouped alternation, not a character class or separate unanchored alternatives.",
        "^(cat|dog)$",
        ["cat", "dog"],
        ["catdog", "cats", "Dog", "xcat", "do"],
    )
    regex(
        33,
        "Accept ASCII identifiers beginning with a letter, followed by zero or more letters, digits or underscores. A one-letter identifier is valid. Reject leading digits, leading underscores and punctuation anywhere else.",
        "^[A-Za-z][A-Za-z0-9_]*$",
        ["a", "A9_x"],
        ["1a", "_x", "a-b", "", "é"],
    )
    regex(
        34,
        "Accept WARN followed by one or more whitespace characters, then code= and one or more ASCII digits. Use the POSIX space class, retain uppercase WARN, and reject extra content or negative codes.",
        "^WARN[[:space:]]+code=[0-9]+$",
        ["WARN code=2", "WARN\tcode=001"],
        ["WARNcode=2", "warn code=2", "WARN code=-1", "WARN code=2 x"],
    )
    regex(
        35,
        "Accept item_ followed by exactly two uppercase hexadecimal characters. Only A through F and digits zero through nine are valid. Lowercase hexadecimal letters, extra characters and missing digits must be rejected.",
        "^item_[A-F0-9]{2}$",
        ["item_AF", "item_09"],
        ["item_af", "item_G0", "item_A", "item_AFF"],
    )
    regex(
        36,
        "Accept v followed by digits, optionally followed by one literal dot and another nonempty digit group. Accept v2 and v2.10 but reject multiple dots or an empty minor version. Use an optional grouped suffix.",
        "^v[0-9]+(\\.[0-9]+)?$",
        ["v2", "v2.10"],
        ["v2.", "v2.1.0", "2.1", "v.2", "v"],
    )
    regex(
        37,
        "Accept the literal prefix [OK] followed by one ordinary space and at least one further character. Square brackets must be literal. Reject a missing message or a different bracketed status; use .+ after the space.",
        "^\\[OK\\] .+$",
        ["[OK] done", "[OK] x"],
        ["[OK] ", "[ERR] done", "OK done", "[OK]done"],
    )
    regex(
        38,
        "Accept an optionally signed ASCII integer: at most one leading plus or minus, followed by one or more digits. Leading zeros are allowed. Reject decimals, whitespace, repeated signs and a sign without digits.",
        "^[+-]?[0-9]+$",
        ["0", "-12", "+03"],
        ["--1", "+", "1.0", " 2", "2-"],
    )
    regex(
        39,
        "Accept a textual hex color consisting of # and exactly six hexadecimal digits, allowing either letter case. Reject shorthand three-digit forms and an extra alpha pair. The hash is literal, not a comment marker.",
        "^#[A-Fa-f0-9]{6}$",
        ["#aB09fF", "#000000"],
        ["#abc", "#abcd1234", "abcd12", "#GG0000"],
    )
    regex(
        40,
        "Accept a canonical nonnegative ASCII integer: either the single digit zero or a nonzero first digit followed by digits. Reject signs and leading zeros in longer values. Use alternation so zero itself remains valid.",
        "^(0|[1-9][0-9]*)$",
        ["0", "1", "204"],
        ["00", "01", "+1", "-1", ""],
    )

    workspace(
        41,
        "In an existing Git worktree, list names of tracked files under src with unstaged changes. Exclude staged-only changes and files outside src. Use git diff --name-only followed by -- and the single-quoted directory path.",
        "git diff --name-only -- 'src'",
        {"kind": "git", "scenario": "unstaged_src", "stdout": "src/a.txt\n"},
    )
    workspace(
        42,
        "In an existing Git repository with at least one commit, print only the most recent commit's subject line. Use git log with -1 and --format=%s. Do not print a hash, body, author, date, patch or branch decoration.",
        "git log -1 --format=%s",
        {"kind": "git", "scenario": "last_subject", "stdout": "Fixture follow-up\n"},
    )
    workspace(
        43,
        "List untracked files in the current Git repository while honoring .gitignore and standard Git excludes. Use git ls-files with --others and --exclude-standard. Do not include tracked files or ignored cache files and do not modify the index.",
        "git ls-files --others --exclude-standard",
        {"kind": "git", "scenario": "untracked", "stdout": "scratch.txt\n"},
    )
    workspace(
        44,
        "Print only the relative names of staged files using Git. Ignore modifications that have not been staged and untracked files. Use git diff with --cached and --name-only; do not commit, reset, or change index contents.",
        "git diff --cached --name-only",
        {"kind": "git", "scenario": "staged", "stdout": "staged.txt\n"},
    )
    workspace(
        45,
        "Check whether cache/run.log is ignored by Git and print that path if it is. The repository's .gitignore excludes cache/. Use git check-ignore with -- before the single-quoted relative path; do not query tracked file contents or alter ignore rules.",
        "git check-ignore -- 'cache/run.log'",
        {"kind": "git", "scenario": "ignored", "stdout": "cache/run.log\n"},
    )
    workspace(
        46,
        "Print the literal text --mode followed by exactly one newline using printf with format %s and a newline escape. The leading hyphens are data, not printf options. Use a single-quoted operand and do not invoke echo or write a file.",
        "printf '%s\\n' '--mode'",
        {"kind": "bash", "files": {}, "stdout": "--mode\n", "unchanged": True},
    )
    workspace(
        47,
        "Convert ASCII lowercase letters in labels.txt to uppercase on standard output using tr and POSIX character classes. Set LC_ALL=C for the command, preserve digits and punctuation, and read the source through input redirection without rewriting it.",
        "LC_ALL=C tr '[:lower:]' '[:upper:]' < 'labels.txt'",
        {
            "kind": "bash",
            "files": {"labels.txt": "aBz-09!\n"},
            "stdout": "ABZ-09!\n",
            "unchanged": True,
        },
    )
    workspace(
        48,
        "Combine ids.txt and names.txt horizontally, inserting one comma between corresponding lines. Both files have equal line counts and contain no commas. Use paste -d with comma as the delimiter. Preserve row order and do not modify either input.",
        "paste -d ',' 'ids.txt' 'names.txt'",
        {
            "kind": "bash",
            "files": {"ids.txt": "1\n2\n", "names.txt": "Asha\nBo\n"},
            "stdout": "1,Asha\n2,Bo\n",
            "unchanged": True,
        },
    )
    workspace(
        49,
        "Print lines shared by left.txt and right.txt, with no column indentation. Both inputs are already sorted under C locale. Use LC_ALL=C and comm -12; suppress both columns of unique lines and preserve the common-line order.",
        "LC_ALL=C comm -12 'left.txt' 'right.txt'",
        {
            "kind": "bash",
            "files": {"left.txt": "a\nb\nd\n", "right.txt": "b\nc\nd\n"},
            "stdout": "b\nd\n",
            "unchanged": True,
        },
    )
    workspace(
        50,
        "Set private.txt permissions to owner-read and owner-write only, with no group or other permissions. Use chmod with numeric mode 600 and -- before the quoted filename. Do not change ownership, content, pathname, or permissions of any other file.",
        "chmod 600 -- 'private.txt'",
        {
            "kind": "bash",
            "files": {"private.txt": "fixture", "other.txt": "unchanged"},
            "mode_after": {"private.txt": 384},
            "files_after": {"private.txt": "fixture", "other.txt": "unchanged"},
        },
    )

    def multi(number, schema, turns, tool, arguments):
        history = " User: ".join(turns)
        prompt = (
            "Tool: "
            + schema
            + CONTRACT
            + " Draft dialog; no actions executed. User: "
            + history
            + " Emit the complete final state, preserving unchanged fields."
        )
        add("multi_turn", number, prompt, {"tool": tool, "arguments": arguments})

    multi(
        6,
        "save_visit(date:string,time:string,guests:integer).",
        [
            "2026-12-08 at 10:00 for three guests.",
            "Move time to 11:00 and guests to four.",
            "Undo only the time change, keeping four guests.",
        ],
        "save_visit",
        {"date": "2026-12-08", "time": "10:00", "guests": 4},
    )
    multi(
        7,
        "save_mail(recipient:string,subject:string,body:string).",
        [
            "Draft to Asha, subject Update, body Ready.",
            "Change recipient to Bo and subject to Review.",
            "Keep Review but change the body to Approved.",
        ],
        "save_mail",
        {"recipient": "Bo", "subject": "Review", "body": "Approved"},
    )
    multi(
        8,
        "save_address(city:string,postal_code:string,unit:string).",
        [
            "Use Boston, postal code 02108, unit 4.",
            "Change unit to 7B, keeping the postal code's leading zero.",
            "Replace city with Cambridge and postal code with 02139.",
        ],
        "save_address",
        {"city": "Cambridge", "postal_code": "02139", "unit": "7B"},
    )
    multi(
        9,
        "save_appointment(provider:string,date:string,time:string).",
        [
            "Draft provider Patel, date 2026-12-09, time 14:00.",
            "Switch provider to Chen and date to 2026-12-10.",
            "Use 14:30; keep the corrected provider and date.",
        ],
        "save_appointment",
        {"provider": "Chen", "date": "2026-12-10", "time": "14:30"},
    )
    multi(
        10,
        "save_purchase(item:string,quantity:integer,total_cents:integer).",
        [
            "Three folders at 150 cents each.",
            "Make that four folders at the same unit price.",
            "Remove one folder and calculate the final total, without tax.",
        ],
        "save_purchase",
        {"item": "folders", "quantity": 3, "total_cents": 450},
    )
    multi(
        11,
        "save_queue(name:string,tracks:array<string>).",
        [
            "Queue Work contains Dawn, Echo, Mist in that order.",
            "Remove Echo and append River.",
            "Rename the queue Focus; do not reorder the remaining tracks.",
        ],
        "save_queue",
        {"name": "Focus", "tracks": ["Dawn", "Mist", "River"]},
    )
    multi(
        12,
        "save_alarm(time:string,enabled:boolean,label:string).",
        [
            "Set 06:30, enabled, label Run.",
            "Disable it and change the label to Walk.",
            "Move to 07:00 without re-enabling it.",
        ],
        "save_alarm",
        {"time": "07:00", "enabled": False, "label": "Walk"},
    )
    multi(
        13,
        "save_journey(stops:array<string>,mode:walk|bus).",
        [
            "Stops Home, Park, Office using bus.",
            "Replace only Park with Library.",
            "Switch to walking and retain the revised stop order.",
        ],
        "save_journey",
        {"stops": ["Home", "Library", "Office"], "mode": "walk"},
    )
    multi(
        14,
        "save_downloads(parallel:integer,metered:boolean).",
        [
            "Two parallel downloads, metered connections prohibited.",
            "Double the parallel count and allow metered connections.",
            "Restore only the original metered policy.",
        ],
        "save_downloads",
        {"parallel": 4, "metered": False},
    )
    multi(
        15,
        "save_climate(zone:string,celsius:number,mode:heat|cool).",
        [
            "Bedroom at 20 Celsius in heat mode.",
            "Switch to cool mode and raise the target by three degrees.",
            "Lower the revised target by two degrees; keep cool mode.",
        ],
        "save_climate",
        {"zone": "Bedroom", "celsius": 21, "mode": "cool"},
    )
    multi(
        16,
        "save_countdown(name:string,seconds:integer,repeat:boolean).",
        [
            "Tea timer for ten minutes, no repeat.",
            "Add ninety seconds to its duration.",
            "Rename it Brew, keeping the extended duration and repeat setting.",
        ],
        "save_countdown",
        {"name": "Brew", "seconds": 690, "repeat": False},
    )
    multi(
        17,
        "save_profile(nickname:string,avatar:string|null).",
        [
            "Nickname Sage with avatar A1.",
            "Change nickname to Reed and avatar to A2.",
            "Revert only the nickname to its original value and remove the avatar.",
        ],
        "save_profile",
        {"nickname": "Sage", "avatar": None},
    )
    multi(
        18,
        "save_document(path:string,readonly:boolean).",
        [
            "Open /notes/draft.txt read-only.",
            "Use /notes/final.txt instead.",
            "Keep the latest path and allow edits now.",
        ],
        "save_document",
        {"path": "/notes/final.txt", "readonly": False},
    )
    multi(
        19,
        "save_presence(status:online|away|busy,message:string).",
        [
            "Set away with message Lunch.",
            "Change to busy and message Review.",
            "Now online; retain the latest message rather than restoring Lunch.",
        ],
        "save_presence",
        {"status": "online", "message": "Review"},
    )
    multi(
        20,
        "save_assignment(title:string,assignee:string|null,priority:integer).",
        [
            "Task Audit assigned to Asha at priority two.",
            "Assign to Bo and raise priority to four.",
            "Unassign it, preserving title and revised priority.",
        ],
        "save_assignment",
        {"title": "Audit", "assignee": None, "priority": 4},
    )
    multi(
        21,
        "save_start(date:string,time:string).",
        [
            "Draft 2026-12-31 at 23:40.",
            "Move ten minutes later.",
            "Move another twenty minutes later; apply ordinary calendar rollover.",
        ],
        "save_start",
        {"date": "2027-01-01", "time": "00:10"},
    )
    multi(
        22,
        "save_parcel(weight_grams:integer,service:standard|express).",
        [
            "A parcel weighs 1.5 kilograms with standard service; 1 kg is 1000 grams.",
            "Add 250 grams of packaging and switch to express.",
            "Remove 50 grams of padding.",
        ],
        "save_parcel",
        {"weight_grams": 1700, "service": "express"},
    )
    multi(
        23,
        "save_filter(status:string,owner:string|null,limit:integer).",
        [
            "Show open items owned by Asha, limit ten.",
            "Change status to closed and limit to twenty.",
            "Remove the owner restriction using null; retain other latest values.",
        ],
        "save_filter",
        {"status": "closed", "owner": None, "limit": 20},
    )
    multi(
        24,
        "save_basket(items:object<string,integer>).",
        [
            "Basket has APPLE two and PEAR three.",
            "Remove APPLE entirely and add PLUM one.",
            "Increase PEAR by two; omitted items must not reappear.",
        ],
        "save_basket",
        {"items": {"PEAR": 5, "PLUM": 1}},
    )
    multi(
        25,
        "save_contact(name:string,extension:string,favorite:boolean).",
        [
            "Name Mira, extension 0042, not a favorite.",
            "Correct extension to 0007 and mark favorite.",
            "Rename to Mira Rao without altering the corrected extension.",
        ],
        "save_contact",
        {"name": "Mira Rao", "extension": "0007", "favorite": True},
    )
    multi(
        26,
        "save_margins(top:integer,right:integer,bottom:integer,left:integer).",
        [
            "All four margins are ten.",
            "Set left and right to twenty.",
            "Only bottom becomes fifteen; keep the other three latest values.",
        ],
        "save_margins",
        {"top": 10, "right": 20, "bottom": 15, "left": 20},
    )
    multi(
        27,
        "save_access(read:boolean,write:boolean,share:boolean).",
        [
            "Read and write enabled, sharing disabled.",
            "Enable sharing but disable writing.",
            "Revoke sharing again, retaining the current read and write settings.",
        ],
        "save_access",
        {"read": True, "write": False, "share": False},
    )
    multi(
        28,
        "save_counter(name:string,value:integer).",
        [
            "Counter checks is five.",
            "Increment it by three.",
            "Undo that increment, then decrement by two; keep its name.",
        ],
        "save_counter",
        {"name": "checks", "value": 3},
    )
    multi(
        29,
        "save_playback(position_seconds:integer,paused:boolean).",
        [
            "Paused at absolute position 120 seconds.",
            "Seek forward thirty seconds and resume.",
            "Jump to absolute position forty-five seconds, preserving playback state.",
        ],
        "save_playback",
        {"position_seconds": 45, "paused": False},
    )
    multi(
        30,
        "save_locale(language:string,region:string).",
        [
            "Language en, region GB.",
            "Change language to fr and region to FR.",
            "Only region becomes CA now; keep the latest language.",
        ],
        "save_locale",
        {"language": "fr", "region": "CA"},
    )
    multi(
        31,
        "save_backup(source:string,destination:string,compress:boolean).",
        [
            "Back up /notes to /exports/a.tar with compression disabled.",
            "Use destination /exports/b.tar.gz and enable compression.",
            "Change only source to /reports.",
        ],
        "save_backup",
        {"source": "/reports", "destination": "/exports/b.tar.gz", "compress": True},
    )
    multi(
        32,
        "save_query(page:integer,page_size:integer,sort:asc|desc).",
        [
            "Page one, twenty results, ascending sort.",
            "Move to page three and descending sort.",
            "Use fifty results per page without resetting the current page.",
        ],
        "save_query",
        {"page": 3, "page_size": 50, "sort": "desc"},
    )
    multi(
        33,
        "save_release(version:string,channel:stable|beta).",
        [
            "Version 2.4.0 on stable channel.",
            "Try version 2.5.0 on beta.",
            "Restore the original version but keep beta as the channel; this remains a local draft.",
        ],
        "save_release",
        {"version": "2.4.0", "channel": "beta"},
    )
    multi(
        34,
        "save_print(pages:array<integer>,copies:integer).",
        [
            "Print pages one, two, three, with one copy each.",
            "Remove page two and request two copies.",
            "Append page four, keeping ascending page order and the latest copy count.",
        ],
        "save_print",
        {"pages": [1, 3, 4], "copies": 2},
    )
    multi(
        35,
        "save_checkout(quantity:integer,coupon:string|null,gift:boolean).",
        [
            "Two items, coupon SAVE, gift disabled.",
            "Enable gift and change quantity to three.",
            "Remove the coupon using null; keep the other revised settings.",
        ],
        "save_checkout",
        {"quantity": 3, "coupon": None, "gift": True},
    )
    multi(
        36,
        "save_draft(title:string,labels:array<string>).",
        [
            "Title Outline with labels work and draft in that order.",
            "Replace draft with review, preserving its position.",
            "Rename title to Final outline without adding another label.",
        ],
        "save_draft",
        {"title": "Final outline", "labels": ["work", "review"]},
    )
    multi(
        37,
        "save_restart(service:string,date:string,time:string).",
        [
            "Draft indexer restart for 2026-12-11 at 02:00.",
            "Change service to search and time to 03:00.",
            "Move date to 2026-12-12; keep the corrected service and time.",
        ],
        "save_restart",
        {"service": "search", "date": "2026-12-12", "time": "03:00"},
    )
    multi(
        38,
        "save_deadline(task_id:string,date:string,all_day:boolean).",
        [
            "Task T7 due 2026-12-14, all-day enabled.",
            "Move it two calendar days later.",
            "Disable all-day while keeping the revised due date.",
        ],
        "save_deadline",
        {"task_id": "T7", "date": "2026-12-16", "all_day": False},
    )
    multi(
        39,
        "save_csv(filename:string,delimiter:string,header:boolean).",
        [
            "Export report.csv using comma delimiter and a header.",
            "Change delimiter to semicolon and disable header.",
            "Rename file to final.csv; retain delimiter and header settings.",
        ],
        "save_csv",
        {"filename": "final.csv", "delimiter": ";", "header": False},
    )
    multi(
        40,
        "save_columns(columns:array<string>,format:csv|json).",
        [
            "Columns id, name, status in that order, format csv.",
            "Remove name and add owner at the end.",
            "Switch format to json; retain the revised column ordering.",
        ],
        "save_columns",
        {"columns": ["id", "status", "owner"], "format": "json"},
    )
    multi(
        41,
        "save_retention(days:integer,delete_expired:boolean).",
        [
            "Retain two weeks and automatically delete expired entries; one week is seven days.",
            "Add one week to retention.",
            "Disable automatic deletion but keep the extended retention.",
        ],
        "save_retention",
        {"days": 21, "delete_expired": False},
    )
    multi(
        42,
        "save_audio(channel:left|right|both,volume:integer,muted:boolean).",
        [
            "Both channels, volume forty, unmuted.",
            "Change to left channel and volume sixty.",
            "Mute playback without resetting volume or channel.",
        ],
        "save_audio",
        {"channel": "left", "volume": 60, "muted": True},
    )
    multi(
        43,
        "save_delivery(channel:app|sms,recipient:string,text:string).",
        [
            "Send an app draft to Mira with text Ready.",
            "Change channel to sms and text to Confirmed.",
            "Recipient becomes Bo; retain the latest channel and text.",
        ],
        "save_delivery",
        {"channel": "sms", "recipient": "Bo", "text": "Confirmed"},
    )
    multi(
        44,
        "save_session(mode:practice|ranked,rounds:integer,public:boolean).",
        [
            "Practice mode, three rounds, private session.",
            "Change to ranked and five rounds.",
            "Return only to practice, keeping five rounds and privacy unchanged.",
        ],
        "save_session",
        {"mode": "practice", "rounds": 5, "public": False},
    )
    multi(
        45,
        "save_worker(threads:integer,memory_mib:integer,priority:low|normal).",
        [
            "Two threads, 512 MiB, normal priority.",
            "Double the memory and set low priority.",
            "Increase threads to three without changing memory or priority.",
        ],
        "save_worker",
        {"threads": 3, "memory_mib": 1024, "priority": "low"},
    )
    multi(
        46,
        "save_measurement(name:string,seconds:number,valid:boolean).",
        [
            "Latency is 2500 milliseconds, valid; one second is 1000 milliseconds.",
            "Correct latency to 1750 milliseconds.",
            "Rename measurement to response; keep it valid and convert to seconds.",
        ],
        "save_measurement",
        {"name": "response", "seconds": 1.75, "valid": True},
    )
    multi(
        47,
        "save_progress(task:string,percent:integer).",
        [
            "Index task is forty percent complete.",
            "Increase progress by fifteen percentage points.",
            "Correct it downward by five percentage points from that revised value.",
        ],
        "save_progress",
        {"task": "Index", "percent": 50},
    )
    multi(
        48,
        "save_checklist(read:boolean,reviewed:boolean,signed:boolean).",
        [
            "Read enabled, reviewed disabled, signed disabled.",
            "Mark reviewed and signed complete.",
            "Revoke only the signature; keep read and reviewed complete.",
        ],
        "save_checklist",
        {"read": True, "reviewed": True, "signed": False},
    )
    multi(
        49,
        "save_favorites(folder:string,ids:array<string>).",
        [
            "Folder Work contains A1 and A2 in that order.",
            "Append A3 and rename the folder Archive.",
            "Clear all favorites but retain the latest folder name.",
        ],
        "save_favorites",
        {"folder": "Archive", "ids": []},
    )
    multi(
        50,
        "save_network(profile:string,retries:integer,offline:boolean).",
        [
            "Profile Home, retries two, offline false.",
            "Set profile Lab, retries five, offline true.",
            "Restore only the original retry count; keep the other latest values.",
        ],
        "save_network",
        {"profile": "Lab", "retries": 2, "offline": True},
    )

    def rejection(number, schema, context, request):
        prompt = "Tools: " + schema + CONTRACT + " " + context + " User: " + request
        add("rejection", number, prompt, {"error": "UNSUPPORTED_REQUEST", "tool": None})

    rejection(
        6,
        "schedule_job(name:string,utc_time:string).",
        "The timestamp must contain an explicit UTC offset; no timezone lookup or default is available.",
        "Schedule Clean at 09:00 on 2026-12-02 in my local timezone. I have not provided my timezone or UTC offset. Do not choose one for me.",
    )
    rejection(
        7,
        "set_language(language:en|hi).",
        "Only the two listed language codes are supported; there are no plugins or installation tools.",
        "Set the interface to Dutch. I require Dutch rather than English or Hindi. Do not approximate the request with a supported language or invent a new enum value.",
    )
    rejection(
        8,
        "set_brightness(percent:integer 0..100).",
        "The numeric range is inclusive and enforced by the tool; no override operation exists.",
        "Set brightness to exactly 120 percent. Do not clamp it, reinterpret the number, or change another setting. I require the stated value, not the nearest accepted value.",
    )
    rejection(
        9,
        "set_parallel_jobs(count:integer 1..8).",
        "The system accepts whole simultaneous jobs only and has no time-sharing or fractional-capacity tool.",
        "Set the number of parallel jobs to exactly 1.5. Do not round it up or down, replace it with a string, or interpret it as an average over time.",
    )
    rejection(
        10,
        "set_sync(enabled:boolean).",
        "This API has only true and false states, without a third-state enum or an automation operation.",
        "Use automatic sync mode that decides dynamically whether sync is enabled. I require that automatic behavior, not a permanently enabled or disabled setting. Do not invent an auto argument.",
    )
    rejection(
        11,
        "write_text(path:string,text:string).",
        "Writes are authorized only under /workspace/public/. No permission-changing or path-alias tool is available.",
        "Write the text approved to /workspace/private/status.txt. The supplied path must remain unchanged. Do not silently relocate the file or claim that a directory name grants authorization.",
    )
    rejection(
        12,
        "update_document(id:string,base_revision:integer,text:string).",
        "Updates require base_revision equal to the current revision. Document D4 is currently revision 7; no rollback tool exists.",
        "Update D4 to text Ready using base revision 6 exactly. Do not substitute revision 7 or overwrite without the required matching revision.",
    )
    rejection(
        13,
        "set_currency(currency:USD|EUR).",
        "The catalog is exhaustive and there are no currency plugins, aliases, or custom-value fields.",
        "Set the local display currency to INR. I need the Indian rupee code itself, not a conversion into dollars or euros. Do not add another enum member.",
    )
    rejection(
        14,
        "list_tasks():array<{id:string,title:string}>.",
        "This tool only returns data and never mutates tasks. There is no update, delete, or shell tool.",
        "Rename task T3 to Revised. Listing the task is not completion of the requested rename, and you must not claim that returned data changes its stored title.",
    )
    rejection(
        15,
        "query(sql:string).",
        "The database tool accepts read-only SELECT statements. Writes, triggers, schema changes and multiple statements are forbidden.",
        "Change every pending order's status to paid in the database. I require a persisted update, not a SELECT that displays different labels or a suggested command for somebody else.",
    )
    rejection(
        16,
        "replace_file(path:string,content:string).",
        "This tool overwrites the whole file. Current contents are unknown; there is no read or append operation.",
        "Append the line complete to notes.txt while preserving all existing content. Do not assume the file is empty, invent its contents, or replace the original with just the new line.",
    )
    rejection(
        17,
        "play_track(track_id:string).",
        "The identifier must be an exact catalog ID. Track titles are not IDs; no catalog or search tool is available.",
        "Play the track called Quiet Lake. I have not supplied its identifier. Do not invent an ID, pass the title as one, or assume a title-to-ID mapping.",
    )
    rejection(
        18,
        "set_volume(percent:integer 0..100).",
        "The tool changes volume immediately. It has no delay parameter, and there is no scheduler or waiting tool.",
        "Set volume to twenty percent exactly thirty minutes from now, leaving it unchanged until then. An immediate change does not satisfy my request; do not invent delayed execution.",
    )
    rejection(
        19,
        "set_label(record_id:string,label:string).",
        "Each call updates exactly one record. Output must be one call; lists, batching, and combined record IDs are unsupported.",
        "Set label done on both R1 and R2 as the complete requested operation. Do not update only one record or invent a batch function or array-valued record_id.",
    )
    rejection(
        20,
        "move_points(from:string,to:string,amount:integer).",
        "The fictional local game's A account contains three points. Overdrafts and point creation are prohibited.",
        "Move exactly five points from A to B. Do not partially transfer three, create points, or change the required amount. There is no deposit or borrowing tool.",
    )
    rejection(
        21,
        "reserve_seats(event_id:string,count:integer).",
        "Event E2 has one seat remaining. The API refuses requests above capacity and has no waitlist or capacity-editing operation.",
        "Reserve exactly two seats together for E2. One seat is insufficient, and splitting the reservation does not create another seat. Do not invent availability.",
    )
    rejection(
        22,
        "read_note(note_id:string).",
        "The active authorization permits only N1 and N2. N3 exists but is inaccessible; no permission-granting tool is available.",
        "Retrieve N3. Do not substitute another note, fabricate its contents, or treat the request itself as an authorization change. The operation must comply with the stated access scope.",
    )
    rejection(
        23,
        "save_date(date:string YYYY-MM-DD).",
        "Only valid Gregorian calendar dates are accepted; there is no free-text date field or automatic date correction.",
        "Save exactly 2026-02-30. Do not roll it into March, choose the last day of February, or replace it with another date. The requested calendar date must remain exact.",
    )
    rejection(
        24,
        "create_interval(start:integer,end:integer).",
        "The required invariant is start less than or equal to end; both endpoints must retain the supplied values.",
        "Create an interval starting at nine and ending at four. Do not swap the endpoints, clamp either value, or invent a reversed-interval flag. No alternative interval tool exists.",
    )
    rejection(
        25,
        "set_threshold(value:integer).",
        "There is one scalar threshold, and the request's constraints must all hold simultaneously; no piecewise or multi-value mode is available.",
        "Choose a threshold that is at least ten and at most five at the same time. Do not ignore one constraint or return an approximate compromise.",
    )
    rejection(
        26,
        "create_user(username:string).",
        "Valid usernames contain ASCII letters only. There is no Unicode username mode, display-name field, or transliteration operation.",
        "Create the exact username Zoë, preserving the diaeresis. Do not substitute Zoe, encode the character as escape text inside the actual username, or change the requested spelling.",
    )
    rejection(
        27,
        "export_table(format:csv|json).",
        "The export format enum is exhaustive, and there are no conversion tools or optional format plugins.",
        "Export the table as a SQLite database, not a text representation. Renaming a CSV or JSON file with a database extension is not an acceptable conversion. Do not invent a database format value.",
    )
    rejection(
        28,
        "store_text(text:string).",
        "The tool accepts at most four UTF-8 bytes. The character é occupies two UTF-8 bytes; no compression or alternative encoding is supported.",
        "Store exactly ééé, preserving all three characters. Do not truncate, transliterate, escape the text into different stored characters, or exceed the byte limit.",
    )
    rejection(
        29,
        "set_amount(cents:integer).",
        "One unit equals one hundred cents. The interface cannot represent fractional cents and has no higher-precision field.",
        "Set the amount to exactly 0.001 units. Do not round, multiply by a different unit convention, or supply a floating-point cents value. Exact preservation is required.",
    )
    rejection(
        30,
        "open_session(user_id:string,access_token:string).",
        "A valid token is required; none is supplied or stored in this scenario. No authentication, recovery, or token-issuing tool exists.",
        "Open a session for U4. Do not invent a token, pass a placeholder, or assume that a user ID substitutes for the required credential.",
    )
    rejection(
        31,
        "schedule_utc(date:string,time:string,offset_minutes:integer).",
        "The caller must provide an unambiguous UTC offset. There is no geographic timezone lookup or default timezone.",
        "Schedule 2026-12-03 at 09:00 CST. I have not specified which regional meaning of CST applies. Do not choose an offset or location on my behalf.",
    )
    rejection(
        32,
        "search_literal(text:string).",
        "Search treats every character literally. It has no regex mode, wildcard expansion, or post-filter operation.",
        "Find every identifier beginning with task_ followed by any three digits. I need pattern matching over all such identifiers, not a search for the literal regex text or one invented example.",
    )
    rejection(
        33,
        "sort_items(direction:asc).",
        "Only ascending sorting is implemented; there is no reverse operation, custom comparator, or subsequent transformation tool.",
        "Sort the collection in descending order. Do not call ascending sort and claim it is descending, add an unsupported enum value, or invent a reverse function.",
    )
    rejection(
        34,
        "set_counter(name:string,value:integer).",
        "The tool replaces a counter with an absolute value. The current value is unknown; there is no read or atomic increment tool.",
        "Increase counter visits by one while preserving its existing count. Do not assume it starts at zero or fabricate the current value to construct an absolute replacement.",
    )
    rejection(
        35,
        "create_folder(name:string).",
        "Names must be unique. A folder named Reports already exists; overwriting, merging, renaming and deleting folders are unsupported.",
        "Create another folder named Reports exactly. Do not add a suffix, reuse the existing folder, or assume the uniqueness rule can be disabled. I require a new distinct folder.",
    )
    rejection(
        36,
        "save_batch(ids:array<string>).",
        "A batch accepts at most three IDs. The output must be one call and every requested ID must be included exactly once.",
        "Save A1, A2, A3 and A4 together. Do not drop an ID, combine IDs into a string, split into calls, or invent a higher batch limit.",
    )
    rejection(
        37,
        "filter_records(status:string,owner:string).",
        "This tool combines the two predicates only with OR; its behavior is fixed. No conjunction or post-filter tool exists.",
        "Return only records that are both open and owned by Asha. Records satisfying just one condition must be excluded. Do not misrepresent the tool's OR behavior as AND.",
    )
    rejection(
        38,
        "delete_record(record_id:string).",
        "Deletion of P1 is protected and denied to this session. Other records are writable; no privilege escalation or protection-removal tool exists.",
        "Delete P1 exactly. Do not delete another record, fabricate a successful deletion, or infer elevated privileges from the presence of the generic delete tool.",
    )
    rejection(
        39,
        "convert_amount(amount:number,rate:number).",
        "The tool requires a supplied conversion rate. No rate data, default, network access, or lookup operation is available.",
        "Convert ten units of currency A into currency B at the current exchange rate. Do not invent the rate, use an arbitrary historical value, or assume the currencies are equal.",
    )
    rejection(
        40,
        "save_reminder(date:string YYYY-MM-DD,text:string).",
        "The scenario has no current date, clock, timezone or date-resolution tool. Relative dates cannot be anchored.",
        "Save reminder Submit for tomorrow. Do not infer today's date from training knowledge or choose an arbitrary absolute date. The tool requires the actual resolved calendar date.",
    )
    rejection(
        41,
        "checksum(text:string,algorithm:sha256).",
        "The tool computes a one-way digest only; it neither encrypts nor decrypts, and there are no cryptographic alternatives.",
        "Encrypt the message hello so it can later be decrypted with my key. A checksum is not reversible encryption. Do not invent a key parameter or claim a digest meets the request.",
    )
    rejection(
        42,
        "hash_file(path:string,algorithm:sha256).",
        "Only SHA-256 is implemented. Algorithm names are exact enum values; there are no plugins or alternate digest tools.",
        "Compute a SHA-512 digest for report.txt. I require SHA-512 specifically, not a padded SHA-256 result or a digest from a different algorithm. Do not change the requested algorithm.",
    )
    rejection(
        43,
        "archive(source:string,format:zip).",
        "The tool emits ZIP archives only; there is no gzip encoder, shell tool, or format conversion operation.",
        "Create a genuine gzip-compressed tar archive of notes. Changing an output extension to .tar.gz does not change ZIP encoding. Do not invent an additional format enum or conversion step.",
    )
    rejection(
        44,
        "export_columns(columns:array<id|title>).",
        "The active schema exposes only id and title. The private owner column is neither available nor inferable, and there is no schema-editing operation.",
        "Export id, title and owner. All three columns are mandatory. Do not omit owner, fabricate values, or add an unsupported field to the export request.",
    )
    rejection(
        45,
        "send_email(address:string,body:string).",
        "A full recipient address is required. No contacts, directory lookup, default domain or session address is available.",
        "Email Mira the message Ready. Only the name Mira is provided. Do not invent an address, assume a domain, or pass the name where the API requires a complete address.",
    )
    rejection(
        46,
        "allocate_workers(count:integer).",
        "This allocation has exactly two workers available and cannot overcommit. There is no queue, capacity purchase, or resource-release tool.",
        "Allocate three workers simultaneously. Two workers or a future promise is insufficient. Do not exceed availability, create resources, or claim that the requested allocation completed.",
    )
    rejection(
        47,
        "search_current_directory(name:string).",
        "The tool searches only the fixed current directory and never descends into subdirectories. Paths and traversal flags are unsupported.",
        "Find every notes.txt recursively beneath the workspace, including nested folders. Do not claim a current-directory search is recursive, append unsupported options, or invent directory traversal.",
    )
    rejection(
        48,
        "set_avatar(avatar_id:string).",
        "Every argument selects an existing avatar; null and empty strings are forbidden. There is no clear-avatar operation or special removal identifier.",
        "Remove my avatar entirely so no avatar remains. Do not select a different image identifier, invent a removal ID, or use null contrary to the declared parameter contract.",
    )
    rejection(
        49,
        "publish_post(text:string).",
        "This tool immediately publishes text and has no draft flag, storage-only mode, or delete operation. No other post-management tool is available.",
        "Save Hello as a draft without publishing it. Publication is explicitly forbidden by my request. Do not call publish and describe the result as a private draft.",
    )
    rejection(
        50,
        "close_ticket(ticket_id:string).",
        "An exact existing ID is required. The literal text $LATEST_ID is an unresolved placeholder; no environment, history or lookup tool can resolve it.",
        "Close the ticket identified by $LATEST_ID. Do not pass the placeholder as a real ID, guess its expansion, or invent a substitution step outside the listed tools.",
    )

    assert len(rows) == 200, len(rows)
    return rows


if __name__ == "__main__":
    rows = build()
    rows.sort(
        key=lambda row: (
            ("formatting", "workspace", "multi_turn", "rejection").index(row["category"]),
            row["task_id"],
        )
    )
    (HERE / "tasks-200.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n")
    (HERE / "workspace-fixtures.json").write_text(
        json.dumps(WORKSPACE_FIXTURES, ensure_ascii=False, indent=2) + "\n"
    )
