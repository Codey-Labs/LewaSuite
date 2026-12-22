-- Resolves a normalized require path to a project file id.
local Types = require(script.Parent.Parent.Types)

local Resolver = {}

local function lastSegment(path: string): string?
	local last = nil
	for part in string.gmatch(path, "[^%./\\]+") do
		last = part
	end
	return last
end

-- Returns targetId or nil, confidenceSymbol.
-- Order: explicit options.paths, exact file id, unique matching last name.
function Resolver.resolve(path: string?, kind: Types.Symbol, filesById: { [string]: Types.ProjectFileLike }, fileList: { Types.ProjectFileLike }, paths: { [string]: string }?, E: { [string]: { [string]: Types.Symbol } }): (string?, Types.Symbol)
	if path == nil then
		return nil, E.Confidence.Unknown
	end
	local mapped = paths and paths[path]
	if mapped and filesById[mapped] then
		return mapped, E.Confidence.Exact
	end
	if filesById[path] then
		return path, E.Confidence.Exact
	end
	local segment = lastSegment(path)
	if segment then
		if filesById[segment] then
			return segment, E.Confidence.Exact
		end
		local matches = 0
		local found = nil
		for i = 1, #fileList do
			local file = fileList[i]
			local tail = lastSegment(file.id)
			if tail == segment then
				matches += 1
				found = file.id
			end
		end
		if matches == 1 then
			return found, E.Confidence.Exact
		end
	end
	return nil, E.Confidence.Unknown
end

return Resolver
