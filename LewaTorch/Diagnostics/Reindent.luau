--!strict
--!optimize 2
-- Diagnostics.Reindent  (task 327)
--
-- Repeatable, validated reindent of a module source from four-space indentation to tabs.
-- Task 323's one-off reindent reclaimed 23,061 chars (189,025 -> 165,964) from Verification with
-- no semantic change; this module makes that operation repeatable and impossible to do by hand.
--
-- SAFETY: refuses a source that contains a long-bracket string (indentation inside one is
-- significant), refuses a result that does not compile, and refuses a result that grew.
-- It never writes unless convertReport says ok.

local Reindent = {}

local function hasLongBracket(src: string): boolean
	if string.find(src, "%[%[", 1) then return true end
	if string.find(src, "%[=%[", 1) then return true end
	if string.find(src, "%[==%[", 1) then return true end
	return false
end

-- A refusal returns the input source unchanged, never nil: a caller that writes
-- `module.Source = r.source` must be safe even when r.ok is false (task 327).
local function refuse(src: string, reason: string)
	return { ok = false, reason = reason, source = src, before = #src, after = #src, saved = 0 }
end

local function split(src: string): { string }
	local lines = {}
	local start = 1
	while true do
		local nl = string.find(src, "\n", start, true)
		if not nl then
			lines[#lines + 1] = string.sub(src, start)
			break
		end
		lines[#lines + 1] = string.sub(src, start, nl - 1)
		start = nl + 1
	end
	return lines
end

function Reindent.convert(src: string): string
	local lines = split(src)
	for i, line in ipairs(lines) do
		local lead, body = 0, line
		while string.sub(body, 1, 4) == "    " do
			body = string.sub(body, 5)
			lead += 1
		end
		if lead > 0 then lines[i] = string.rep("\t", lead) .. body end
	end
	return table.concat(lines, "\n")
end

function Reindent.convertReport(src: string)
	local before = #src
	if hasLongBracket(src) then
		return refuse(src, "source contains a long-bracket string; indentation inside it is significant")
	end
	local out = Reindent.convert(src)
	local fn, err = loadstring(out)
	if not fn then
		return refuse(src, "reindented source does not compile: " .. tostring(err))
	end
	if #out > before then
		return refuse(src, string.format("reindent grew source %d -> %d", before, #out))
	end
	return { ok = true, source = out, before = before, after = #out, saved = before - #out }
end

function Reindent.apply(module: ModuleScript)
	local r = Reindent.convertReport(module.Source)
	if r.ok then
		module.Source = r.source
	end
	return r
end

return Reindent
