-- Finds functions with identical code in two or more files.
local Types = require(script.Parent.Parent.Types)

local Duplicates = {}

local function normalize(text: string): string
	-- Collapse whitespace so formatting changes do not hide a duplicate.
	local collapsed = string.gsub(text, "%s+", " ")
	return (string.match(collapsed, "^%s*(.-)%s*$"))
end

type Group = {
	key: string,
	text: string,
	locations: { Types.DuplicateLocation },
	files: { [string]: boolean },
}

function Duplicates.compute(fileList: { Types.ProjectFileLike }, options: Types.Options?, E: { [string]: { [string]: Types.Symbol } }): { Types.DuplicateGroup }
	local minLength = options and options.duplicatesMinLength or 20
	local groups: { [string]: Group } = {}
	local order: { Group } = {}
	for fi = 1, #fileList do
		local file = fileList[fi]
		local functions = file.doc:Functions()
		for i = 1, #functions do
			local func = functions[i]
			local text = file.doc:Text(func)
			if #text >= minLength then
				local key = normalize(text)
				local group = groups[key]
				if not group then
					group = { key = key, text = text, locations = {}, files = {} }
					groups[key] = group
					order[#order + 1] = group
				end
				group.locations[#group.locations + 1] = {
					fileId = file.id,
					location = func.location,
					node = func,
				}
				group.files[file.id] = true
			end
		end
	end

	local results = {}
	for i = 1, #order do
		local group = order[i]
		local distinctFiles = 0
		for _ in pairs(group.files) do
			distinctFiles += 1
		end
		if distinctFiles >= 2 then
			local locations = group.locations
			results[#results + 1] = {
				issue = E.Issues.DuplicateFunction,
				kind = E.Issues.DuplicateFunction,
				severity = E.Severity.Info,
				text = group.text,
				locations = locations,
				files = group.files,
				message = `identical function found in {distinctFiles} files`,
			}
		end
	end
	return results
end

return Duplicates
