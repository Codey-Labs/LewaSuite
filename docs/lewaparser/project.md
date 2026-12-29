---
description: "Parse many files, resolve require edges, query dependency graphs, and fix code across files."
---

# Projects

[Project](/api/Project) adds a multi-file layer. Each file keeps the full single-file [Doc](/api/Doc) API. The project also resolves `require` edges, answers graph questions, runs rules across files, and infers module export types.

## Create a project

Pass an array of `{ id, source }` records or a map of id to source. `Project.new(files, options?)` parses every file and builds the edges immediately.

```lua
local LewaParser = require(ReplicatedStorage.LewaParser)

local project = LewaParser.Project.new({
	Main = [[
		local Util = require(script.Parent.Util)
		local Config = require(script.Parent.Config)
		print(Util.run(Config.value))
	]],
	Util = [[
		local Config = require(script.Parent.Config)
		return { run = function(v) return v + Config.value end }
	]],
	Config = "return { value = 1 }",
})

print(#project:Files()) -- 3
print(project:File("Main").doc.ok) -- true
```

The array form works too:

```lua
local project = LewaParser.Project.new({
	{ id = "Main", source = [[
		local Util = require(script.Parent.Util)
		Util.run()
	]] },
	{ id = "Util", source = "return { run = function() end }" },
})
```

## Project properties

| Property | Type | Description |
| --- | --- | --- |
| `options` | table | Parse options for the project. |
| `Enums` | table | Enum table. |
| `fileList` | array | Project files in order. |
| `files` | table | Project files by id. |
| `edges` | array | All require edges. |

Each project file has:

| Field | Type | Description |
| --- | --- | --- |
| `id` | string | File id. |
| `source` | string | Current source text. |
| `doc` | Doc | Parsed Doc for the file. |
| `requires` | array | Require records with `target` and `confidence` filled when resolved. |
| `dependencies` | array | Unique target file ids this file requires. |
| `dependents` | array | Unique file ids that require this file. |

## Parse and update

| Method | Returns | Description |
| --- | --- | --- |
| `ParseAll()` | Project | Parse every file again and rebuild all edges. |
| `UpdateFile(id, source)` | Project | Reparse one file and refresh all edges. |

`UpdateFile` reuses the Doc objects of other files. It does not parse them again. If `id` is new, it adds the file at the end of the file list.

```lua
project:UpdateFile("Config", "return { value = 5 }")

local other = project:File("Main").doc
project:ParseAll()
print(project:File("Main").doc ~= other) -- true

project:UpdateFile("NewFile", "return 1")
print(#project:Files()) -- 4
print(project:File("NewFile").id) -- NewFile
```

`ParseAll` and `UpdateFile` clear cached rule issues and cached type inference.

## Require edges

Each require edge has these fields:

| Field | Type | Description |
| --- | --- | --- |
| `from` | string | File id that contains the require. |
| `to` | string? | Resolved target file id, or `nil`. |
| `raw` | string | Raw argument text. |
| `path` | string? | Normalized require path, or `nil` for computed arguments. |
| `kind` | symbol | From `Enums.RequireKinds`: `Script`, `Game`, `Path`, `String`, or `Computed`. |
| `line`, `column` | number | 0-based start of the call. |
| `location` | location? | Call location. |
| `confidence` | symbol | `Enums.Confidence.Exact` or `Enums.Confidence.Unknown`. |
| `node` | node? | Require call node. |
| `argument` | node? | First argument node. |

### Resolution rules

The resolver checks these steps in order:

1. If `options.paths` maps `path` to an existing file id, use it with `Exact` confidence.
2. If `path` is an exact file id, use it with `Exact`.
3. Take the last segment of `path`. It splits on `.`, `/`, and `\`.
   - If that segment is an exact file id, use it with `Exact`.
   - If exactly one project file id ends with that segment, use that file with `Exact`.
4. Otherwise, leave `to` as `nil` with `Unknown` confidence.

:::note
Several files with the same last name do not resolve. Add an entry in `options.paths` to choose one.
:::

```lua
local project = LewaParser.Project.new({
	main = "local util = require('./util')",
	util = "return {}",
}, {
	paths = {
		["./util"] = "util",
	},
})

local edge = project:Relations()[1]
print(edge.from) -- main
print(edge.to) -- util
print(edge.confidence == LewaParser.Enums.Confidence.Exact) -- true
```

`Enums.Confidence` has two values: `Exact` and `Unknown`.

### Require kinds

| Kind | Example | Notes |
| --- | --- | --- |
| `Script` | `require(script.Parent.Util)` | Path starts at `script`. |
| `Game` | `require(game.ReplicatedStorage.Config)` | Path starts at `game`. |
| `Path` | `require(ReplicatedStorage.Util)` | Static field path with another root. |
| `String` | `require("./Util")` | String literal that does not start with `script` or `game`. |
| `Computed` | `require(name)` | No static path. `path` is `nil`. |

Static path forms include `script.Parent.Util`, `script.Parent:WaitForChild("Util")`, `script["Util"]`, and parentheses around a static path.

## Graph queries

| Method | Returns |
| --- | --- |
| `Files()` | All project files in order. |
| `File(id)` | One project file, or `nil`. |
| `Relations()` | All require edges. |
| `Dependencies(id)` | Unique ids that one file directly requires, in source order. |
| `Dependents(id)` | Unique ids that directly require one file, in project order. |
| `Cycles()` | Each require cycle as an array of file ids. |
| `Orphans()` | Files with no dependents. |
| `Unused()` | Resolved requires that are not used. |
| `Path(from, to)` | Shortest require chain from one file to another, both ends included, or `nil`. |
| `Find(kindOrKinds)` | Nodes across all files as `{ fileId, node }`, in file order. |
| `CommonDeps(...)` | Dependencies shared by two or more files. Accepts varargs or one array. |
| `Impact(id)` | Files that depend on one file, directly or through other files, in project order. |
| `TopoOrder()` | File ids in dependency order, dependencies first. |

### Main project example

With the `Main`, `Util`, `Config` project above:

```lua
local E = LewaParser.Enums

print(table.concat(project:Dependencies("Main"), ", ")) -- Util, Config
print(table.concat(project:Dependents("Config"), ", ")) -- Main, Util
print(table.concat(project:Orphans(), ", ")) -- Main
print(table.concat(project:CommonDeps("Main", "Util"), ", ")) -- Config
print(table.concat(project:Impact("Config"), ", ")) -- Main, Util
print(table.concat(project:Path("Main", "Config"), " -> ")) -- Main -> Config
print(table.concat(project:TopoOrder(), ", ")) -- Config, Util, Main
```

`Path(from, to)` returns `nil` when either file is unknown or no chain exists. It returns `{ from }` when `from` equals `to`.

### Cycles

`Cycles()` looks for cycles in the dependency graph. Each cycle is an array of file ids.

```lua
local cyc = LewaParser.Project.new({
	A = [[
		local B = require(script.B)
		return B
	]],
	B = [[
		local A = require(script.A)
		return A
	]],
})

local cycles = cyc:Cycles()
print(#cycles) -- 1
print(table.concat(cycles[1], ", ")) -- A, B
```

`TopoOrder()` skips back edges in a cycle so every file appears once.

### Find nodes across files

```lua
local returns = project:Find(E.Statements.Return)

for _, hit in ipairs(returns) do
	print(hit.fileId, hit.node.kind == E.Statements.Return)
end
-- Config true
-- Util true
-- Util true
```

### Unused requires

`Unused()` reports resolved requires (`Exact`) that are assigned to a single local or single assignment target and never read. It skips exported bindings and requires without a resolved target.

Each issue has `fileId`, `target`, `kind` (`UnusedRequiredModule`), `reason` (`NeverRead`), `severity` (`Warning`), `name`, `variable`, `raw`, `path`, `node`, `location`, and `message`.

```lua
local p = LewaParser.Project.new({
	A = [[
		local unused = 1
		print(1)
		local B = require(script.B)
	]],
	B = "return { x = 1 }",
})

for _, issue in ipairs(p:Unused()) do
	print(issue.fileId, issue.kind == E.Issues.UnusedRequiredModule, issue.message)
end
-- A true module 'script.B' is required but never used
```

## Cross-file edits

`RenameGlobal(oldName, newName)` returns one record per file that has edits:

```lua
{ fileId = string, edits = { Edit } }
```

Apply each edit list to the file Doc and update the project when you want to keep the new source.

```lua
local p = LewaParser.Project.new({
	A = "print(1)",
	B = "print(2)",
	C = "return 3",
})

local records = p:RenameGlobal("print", "log")
print(#records) -- 2

for _, record in ipairs(records) do
	local source = p:File(record.fileId).doc:Apply(record.edits)
	p:UpdateFile(record.fileId, source)
end

print(p:File("A").source) -- log(1)
print(p:File("C").source) -- return 3
```

## Cross-file analysis

| Method | Returns |
| --- | --- |
| `UnusedVariables()` | Unused variable issues from every file. Each issue has `fileId`. |
| `Audit()` | Audit issues from every file. Each issue has `fileId`. |
| `RunRules(options?)` | Rule issues from every file. Each issue has `fileId`. |
| `FixRules(issues?, options?)` | Changed sources or errors per file. |

`RunRules()` with no options caches its result until `ParseAll` or `UpdateFile` changes the project. Passing options runs fresh.

### Run and fix rules

```lua
local E = LewaParser.Enums
local Rules = LewaParser.Rules

local noPrint = Rules.define({
	id = "my.no-print",
	appliesTo = E.Expressions.Call,
	check = function(ctx, node)
		local callee = node.callee
		if callee.kind == E.Expressions.Global and callee.name == "print" then
			return { message = "avoid print", node = callee }
		end
		return nil
	end,
	fix = function(ctx, issue)
		return ctx:Replace(issue.node, "log")
	end,
})

local project = LewaParser.Project.new({
	A = "print(1)",
	B = "return 2",
	C = [[
		print(3)
		print(4)
	]],
}, {
	rules = { noPrint },
})

local issues = project:RunRules()
print(#issues) -- 3

local fixed = project:FixRules(issues)
for _, record in ipairs(fixed) do
	if record.source then
		print(record.fileId, record.source)
	else
		print(record.fileId, record.error)
	end
end
-- A log(1)
-- C			log(3)
--		log(4)
```

`FixRules(issues?, options?)` groups issues by `fileId`, runs `doc:FixRules` for each file, and returns records in file order:

- `{ fileId, source }` when a file changed.
- `{ fileId, error }` when a fix failed.

Files without issues are skipped. Pass `issues` from `project:RunRules()` to fix only those issues, or pass `nil` to fix all active issues.

## Type inference

`InferTypes()` returns a map from file id to type information:

```lua
{
	fileId = string,
	exportType = { type_ = node, text = string, exported = boolean? },
	exported = boolean,
	annotations = { TypeAnnotation },
}
```

Inference resolves require edges, including export-based cyclic requires. It uses the project's topological order and caches its result until `ParseAll` or `UpdateFile` changes the project.

`ModuleType(id)` returns the inferred export type for one file, or `nil` when no type is available.

```lua
print(project:ModuleType("Config").text) -- {value: number}
print(project:ModuleType("Util").text) -- {run: (v: number) -> number}

local info = project:InferTypes().Main
print(info.fileId) -- Main
for _, annotation in ipairs(info.annotations) do
	print(annotation.name, annotation.text, annotation.inferred)
end
```

Each `annotations` entry combines explicit annotations from the Doc with inferred module-aware annotations. Inferred items have `inferred = true`.

## Stats

`Stats()` returns `{ files = { FileStats }, total = FileStats }`.

Each per-file entry has `id`, `lines`, `bytes`, `statements`, `functions`, `loops`, `branches`, `maxNesting`, and `score`.

The `total` entry has `files`, `lines`, `bytes`, `statements`, `functions`, `loops`, `branches`, and `maxNesting`. It does not include `score`. Use a per-file `score` when you need one.

```lua
local stats = project:Stats()
print(stats.total.files) -- 3
print(stats.total.lines > 0) -- true
print(stats.files[1].id, stats.files[1].score)
```

## Duplicates

`Duplicates()` finds functions with the same text in two or more files. It collapses whitespace before comparing. Functions shorter than `options.duplicatesMinLength` (default `20`) are skipped.

Each group has:

| Field | Description |
| --- | --- |
| `kind`, `issue` | `Enums.Issues.DuplicateFunction`. |
| `severity` | `Enums.Severity.Info`. |
| `text` | Source text of the function. |
| `locations` | Array of `{ fileId, location, node }`. |
| `files` | Set of file ids with this function. |
| `message` | `identical function found in N files`. |

```lua
local p = LewaParser.Project.new({
	A = [[
		local function same() return 1 + 2 end
		return same
	]],
	B = [[
		local function same() return 1 + 2 end
		return same
	]],
})

local groups = p:Duplicates()
print(#groups) -- 1
print(groups[1].message) -- identical function found in 2 files
print(#groups[1].locations) -- 2
```

## Next steps

- [Rules](./rules.md): define rules and packs.
- [Analysis](./analysis.md): single-file analysis methods.
- [Project API](/api/Project): generated method list.
