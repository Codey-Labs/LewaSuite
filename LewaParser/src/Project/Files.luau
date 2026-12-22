-- Normalizes project file input and parses each file into a File record.
local Types = require(script.Parent.Parent.Types)
local Doc = require(script.Parent.Parent.Doc)

local Files = {}

-- Accepts either an array of { id = string, source = string } or a map
-- { [id] = source }. Returns an ordered array of { id, source }.
function Files.normalize(input: { Types.FileInput } | { [string]: string }): { { id: string, source: string } }
	assert(type(input) == "table", "Project files must be a table")
	local result: { { id: string, source: string } } = {}
	local count = 0
	for key, value in pairs(input) do
		if type(value) == "table" and value.source ~= nil then
			local entry = value :: Types.FileInput
			count += 1
			result[count] = { id = tostring(entry.id or key), source = entry.source }
		elseif type(key) == "number" then
			local entry = value :: Types.FileInput
			count += 1
			result[count] = { id = tostring(entry.id), source = entry.source }
		elseif type(key) == "string" then
			-- Map form: key is id, value is source.
			count += 1
			result[count] = { id = key, source = value :: string }
		end
	end
	-- Array entries stay in their given order; map entries sort by id for
	-- deterministic output.
	local allArrays = true
	local arrayInput = input :: { [number]: Types.NodeValue }
	for i = 1, #result do
		if type(arrayInput[i]) ~= "table" then
			allArrays = false
			break
		end
	end
	if not allArrays then
		table.sort(result, function(a: { id: string, source: string }, b: { id: string, source: string })
			return a.id < b.id
		end)
	end
	return result
end

-- Parses every file. Returns the ordered list of File records.
function Files.parseAll(pairs: { { id: string, source: string } }, options: Types.Options?): { Types.ProjectFileLike }
	local files = {}
	for i = 1, #pairs do
		local entry = pairs[i]
		local doc = Doc.new(entry.source, options)
		files[i] = {
			id = entry.id,
			source = entry.source,
			doc = doc,
			requires = {},
			dependencies = {},
			dependents = {},
		}
	end
	return files
end

return Files
