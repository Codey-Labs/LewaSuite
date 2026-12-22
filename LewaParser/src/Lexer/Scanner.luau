-- Character cursor with line and column tracking. Positions are 1-based byte
-- indexes. Line and column are 0-based.
local Types = require(script.Parent.Parent.Types)

local PublicMethods, PrivateMethods = {}, {}
local PublicAPI, PrivateAPI = { __index = PublicMethods }, { __index = PrivateMethods }

-- Types ----------------------------------------------------------------------

type Public = {
	source: string,
	length: number,
	index: number,
	line: number,
	column: number,
}

type Private = {}

export type Scanner = typeof(setmetatable({} :: Public, PublicAPI))
type ScannerPrivate = typeof(setmetatable({} :: Private, PrivateAPI))

local Private = setmetatable({} :: { [Scanner]: ScannerPrivate }, { __mode = "k" })

local Exposed = {}

-- Private methods -------------------------------------------------------------

-- (none yet)

-- Public methods --------------------------------------------------------------

-- Move the cursor to newIndex (position after the last consumed character) and
-- update line and column. Newlines in the consumed range are counted.
function PublicMethods:advanceTo(newIndex: number): ()
	local source = self.source
	local from = self.index
	local limit = newIndex - 1
	if from <= limit then
		local nl = string.find(source, "\n", from, true)
		if not nl or nl > limit then
			self.column += newIndex - from
		else
			local last = nl
			local lines = 0
			while nl and nl <= limit do
				lines += 1
				last = nl
				nl = string.find(source, "\n", nl + 1, true)
			end
			self.line += lines
			self.column = newIndex - last - 1
		end
	end
	self.index = newIndex
end

function PublicMethods:location(beginLine: number, beginColumn: number, endLine: number, endColumn: number): Types.Location
	return {
		begin = { line = beginLine, column = beginColumn },
		end_ = { line = endLine, column = endColumn },
	}
end

-- Constructor ----------------------------------------------------------------

function Exposed.new(source: string, startLine: number?, startColumn: number?): Scanner
	local self = setmetatable({
		source = source,
		length = #source,
		index = 1,
		line = startLine or 0,
		column = startColumn or 0,
	} :: Public, PublicAPI)
	local private = setmetatable({} :: Private, PrivateAPI)
	Private[self] = private
	return self
end

return Exposed
