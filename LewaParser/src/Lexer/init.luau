--!native
--!optimize 2
-- Converts source text into a token list, comment list, and error list.
local Types = require(script.Parent.Types)
local T: Types.TokenKindTable = require(script.TokenKinds)
local Keywords = require(script.Keywords)
local Numbers = require(script.Numbers)
local Strings = require(script.Strings)
local Interpolated = require(script.Interpolated)
local LongBracket = require(script.LongBracket)
local Confusables = require(script.Confusables)

local Lexer = {}

local byte = string.byte
local sub = string.sub
local format = string.format

local twoCharKind: { [number]: number } = {}
local twoCharText: { [number]: string } = {}
local function addPair(word: string, kind: number): ()
	local key = byte(word, 1) * 256 + byte(word, 2)
	twoCharKind[key] = kind
	twoCharText[key] = word
end

addPair("..", T.DotDot)
addPair("::", T.DoubleColon)
addPair("==", T.EqEq)
addPair("~=", T.NotEq)
addPair("<=", T.Le)
addPair(">=", T.Ge)
addPair("->", T.Arrow)
addPair("+=", T.PlusEq)
addPair("-=", T.MinusEq)
addPair("*=", T.StarEq)
addPair("/=", T.SlashEq)
addPair("%=", T.PercentEq)
addPair("^=", T.CaretEq)

local oneCharKind: { [number]: number } = {}
local oneCharText: { [number]: string } = {}
local pairStart: { [number]: boolean } = {}
local function addSingle(ch: string, kind: number): ()
	local code = byte(ch, 1)
	oneCharKind[code] = kind
	oneCharText[code] = ch
end

addSingle("+", T.Plus)
addSingle("-", T.Minus)
addSingle("*", T.Star)
addSingle("/", T.Slash)
addSingle("%", T.Percent)
addSingle("^", T.Caret)
addSingle("#", T.Hash)
addSingle("=", T.Eq)
addSingle("<", T.Lt)
addSingle(">", T.Gt)
addSingle(".", T.Dot)
addSingle("?", T.Question)
addSingle(":", T.Colon)
addSingle(";", T.Semicolon)
addSingle(",", T.Comma)
addSingle("(", T.LParen)
addSingle(")", T.RParen)
addSingle("{", T.LBrace)
addSingle("}", T.RBrace)
addSingle("[", T.LBracket)
addSingle("]", T.RBracket)
addSingle("|", T.Pipe)
addSingle("&", T.Amp)
addSingle("@", T.At)

pairStart[byte("+", 1)] = true
pairStart[byte("-", 1)] = true
pairStart[byte("*", 1)] = true
pairStart[byte("%", 1)] = true
pairStart[byte("^", 1)] = true
pairStart[byte("=", 1)] = true
pairStart[byte("<", 1)] = true
pairStart[byte(">", 1)] = true
pairStart[byte(":", 1)] = true
pairStart[byte("~", 1)] = true

-- Byte dispatch codes for the first byte of a token.
local byteAction: { [number]: number } = {}
for c = 65, 90 do
	byteAction[c] = 1
end
for c = 97, 122 do
	byteAction[c] = 1
end
byteAction[95] = 1
for c = 48, 57 do
	byteAction[c] = 2
end
byteAction[34] = 3
byteAction[39] = 3
byteAction[46] = 4
byteAction[91] = 5
byteAction[47] = 6
byteAction[96] = 7
for c = 128, 255 do
	byteAction[c] = 8
end

local scanNumber = Numbers.scan
local scanString = Strings.scan
local scanInterpolatedChunk = Interpolated.scanChunk
local openLongBracket = LongBracket.openLevel
local findLongBracketClose = LongBracket.findClose
local keywords = Keywords
local confusables = Confusables

local function toBytes(source: string, length: number): { number }
	if length == 0 then
		return {}
	end
	if length <= 50000 then
		return { byte(source, 1, length) }
	end
	local bytes = {}
	local pos = 1
	while pos <= length do
		local last = pos + 49999
		if last > length then
			last = length
		end
		local chunk = { byte(source, pos, last) }
		local base = pos - 1
		for k = 1, #chunk do
			bytes[base + k] = chunk[k]
		end
		pos = last + 1
	end
	return bytes
end

local function decodeUnicode(source: string, index: number, length: number): (number, number?)
	local ok, codepoint = pcall(utf8.codepoint, source, index)
	if not ok or type(codepoint) ~= "number" then
		return index + 1, nil
	end
	local nextIndex = utf8.offset(source, 2, index)
	if not nextIndex then
		nextIndex = length + 1
	end
	return nextIndex, codepoint
end

-- Advances a line/column pair over bytes in [from, to).
local function advanceRange(bytes: { number }, from: number, to: number, line: number, column: number): (number, number)
	for pos = from, to - 1 do
		if bytes[pos] == 10 then
			line += 1
			column = 0
		else
			column += 1
		end
	end
	return line, column
end

local function addError(
	errors: { Types.ErrorRecord },
	message: string,
	hint: string?,
	beginLine: number,
	beginColumn: number,
	endLine: number,
	endColumn: number
): ()
	errors[#errors + 1] = {
		message = message,
		hint = hint,
		location = {
			begin = { line = beginLine, column = beginColumn },
			end_ = { line = endLine, column = endColumn },
		},
	}
end

-- Returns tokens, comments, errors.
function Lexer.tokenize(
	source: string,
	options: Types.LexerOptions?
): ({ Types.Token }, { Types.Comment }, { Types.ErrorRecord })
	local startPosition = options and options.startPosition
	local line = if startPosition then startPosition.line else 0
	local column = if startPosition then startPosition.column else 0
	local length = #source
	local index = 1
	local captureComments = not options or options.captureComments ~= false
	local allowInteger = options ~= nil and options.allowInteger == true
	local tokens: { Types.Token } = {}
	local tokenCount = 0
	local comments: { Types.Comment } = {}
	local commentCount = 0
	local errors: { Types.ErrorRecord } = {}
	-- Stack of interpolated strings whose expression is being tokenized.
	local interpStack: { { braceDepth: number } }? = nil
	local interpDepth = 0

	local bytes = toBytes(source, length)

	while true do
		-- Skip whitespace and update the current line/column.
		local b = 0
		while index <= length do
			b = bytes[index]
			if b == 32 or b == 9 or b == 11 or b == 12 then
				index += 1
				column += 1
			elseif b == 13 then
				index += 1
				column += 1
			elseif b == 10 then
				index += 1
				line += 1
				column = 0
			else
				break
			end
		end
		local startIndex = index
		if index > length then
			local offset = length + 1
			tokenCount += 1
			tokens[tokenCount] = {
				kind = T.Eof,
				startIndex = offset,
				endIndex = length,
				line = line,
				column = column,
				endLine = line,
				endColumn = column,
				value = nil,
				raw = "",
			}
			break
		end
		index = startIndex
		local i = index

		if b == 45 and bytes[i + 1] == 45 then -- comment
			local commentStart = i
			local beginLine = line
			local beginColumn = column
			local level, contentStart = nil, nil
			if bytes[i + 2] == 91 then
				level, contentStart = openLongBracket(source, i + 2, length)
			end
			if level and contentStart then
				local closeStart, closeEnd = findLongBracketClose(source, contentStart, length, level)
				if closeStart and closeEnd then
					local text = sub(source, contentStart, closeStart - 1)
					index = closeEnd + 1
					line, column = advanceRange(bytes, commentStart, index, beginLine, beginColumn)
					if captureComments then
						commentCount += 1
						comments[commentCount] = {
							text = text,
							raw = sub(source, commentStart, closeEnd),
							isLong = true,
							startIndex = commentStart,
							endIndex = closeEnd,
							location = {
								begin = { line = beginLine, column = beginColumn },
								end_ = { line = line, column = column },
							},
						}
					end
				else
					index = length + 1
					line, column = advanceRange(bytes, commentStart, index, beginLine, beginColumn)
					addError(errors, "unterminated comment", nil, beginLine, beginColumn, line, column)
					if captureComments then
						commentCount += 1
						comments[commentCount] = {
							text = sub(source, contentStart),
							raw = sub(source, commentStart),
							isLong = true,
							startIndex = commentStart,
							endIndex = length,
							location = {
								begin = { line = beginLine, column = beginColumn },
								end_ = { line = line, column = column },
							},
						}
					end
				end
			else
				local j = i + 2
				while j <= length do
					if bytes[j] == 10 then
						break
					end
					j += 1
				end
				local stop = j
				local textEnd = stop - 1
				if textEnd >= i + 2 and bytes[textEnd] == 13 then
					textEnd -= 1
				end
				local text = sub(source, i + 2, textEnd)
				index = stop
				column += stop - commentStart
				if captureComments then
					commentCount += 1
					comments[commentCount] = {
						text = text,
						raw = sub(source, commentStart, textEnd),
						isLong = false,
						startIndex = commentStart,
						endIndex = textEnd,
						location = {
							begin = { line = beginLine, column = beginColumn },
							end_ = { line = line, column = column },
						},
					}
				end
			end
		else
			local beginLine = line
			local beginColumn = column

			local kind: number? = nil
			local value: number | string | nil = nil
			local raw = ""
			local newIndex = i
			local errorMsg: string? = nil
			local errorHint: string? = nil
			local isNumber = false
			local parseResult: string? = nil
			local isInteger: boolean? = nil
			local low: number? = nil
			local high: number? = nil
			local quoteStyle: string? = nil
			local blockDepth: number? = nil
			local multiline = false

			local action = byteAction[b] or 0
			if action == 0 then
				if interpDepth > 0 and (b == 125 or b == 123) then
					if b == 125 then
						local top = (interpStack :: { { braceDepth: number } })[interpDepth]
						if top.braceDepth > 0 then
							top.braceDepth -= 1
							newIndex = i + 1
							kind = T.RBrace
							raw = "}"
						else
							-- End of the interpolation expression: scan the next chunk.
							local chunkIndex, chunk, rawChunk, terminator, err =
								scanInterpolatedChunk(source, i + 1, length, bytes)
							newIndex = chunkIndex
							errorMsg = err
							value = chunk
							raw = rawChunk
							multiline = true
							if terminator == "{" then
								kind = T.InterpMid
							else
								kind = T.InterpEnd
								local stack = interpStack :: { { braceDepth: number } }
								stack[interpDepth] = nil
								interpDepth -= 1
							end
						end
					else
						(interpStack :: { { braceDepth: number } })[interpDepth].braceDepth += 1
						newIndex = i + 1
						kind = T.LBrace
						raw = "{"
					end
				else
					local pairKind = nil
					if pairStart[b] then
						local nb = bytes[i + 1] or 0
						local key = b * 256 + nb
						pairKind = twoCharKind[key]
						if pairKind then
							local text = twoCharText[key]
							newIndex = i + 2
							kind = pairKind
							value = text
							raw = text
						end
					end
					if not pairKind then
						local singleKind = oneCharKind[b]
						if singleKind then
							newIndex = i + 1
							kind = singleKind
							local text = oneCharText[b]
							value = text
							raw = text
						else
							local c = sub(source, i, i)
							newIndex = i + 1
							errorMsg = `unexpected character '{c}'`
						end
					end
				end
			elseif action == 1 then
				local wordEnd = i + 1
				while wordEnd <= length do
					local c = bytes[wordEnd]
					if (c >= 48 and c <= 57)
						or (c >= 65 and c <= 90)
						or (c >= 97 and c <= 122)
						or c == 95
					then
						wordEnd += 1
					else
						break
					end
				end
				local word = sub(source, i, wordEnd - 1)
				newIndex = wordEnd
				local keyword = keywords[word]
				kind = if keyword then keyword else T.Name
				value = word
				raw = word
			elseif action == 2 then
				local nIndex, nValue, nRaw, nErr, nParseResult, nIsInteger, nLow, nHigh =
					scanNumber(source, i, length, allowInteger, bytes)
				newIndex = nIndex
				kind = T.Number
				value = nValue
				raw = nRaw
				errorMsg = nErr
				isNumber = true
				parseResult = nParseResult
				isInteger = nIsInteger
				low = nLow
				high = nHigh
			elseif action == 3 then -- " or '
				local sIndex, sValue, sRaw, sErr = scanString(source, i, length, bytes)
				newIndex = sIndex
				kind = T.String
				value = sValue
				raw = sRaw
				errorMsg = sErr
				quoteStyle = if b == 34 then "double" else "single"
				multiline = true
			elseif action == 4 then -- . or .. or ... or number
				local nb = bytes[i + 1]
				if nb and nb >= 48 and nb <= 57 then
					local nIndex, nValue, nRaw, nErr, nParseResult, nIsInteger, nLow, nHigh =
						scanNumber(source, i, length, allowInteger, bytes)
					newIndex = nIndex
					kind = T.Number
					value = nValue
					raw = nRaw
					errorMsg = nErr
					isNumber = true
					parseResult = nParseResult
					isInteger = nIsInteger
					low = nLow
					high = nHigh
				elseif nb == 46 then
					if bytes[i + 2] == 46 then
						newIndex = i + 3
						kind = T.DotDotDot
						value = "..."
						raw = "..."
					elseif bytes[i + 2] == 61 then
						newIndex = i + 3
						kind = T.DotDotEq
						value = "..="
						raw = "..="
					else
						newIndex = i + 2
						kind = T.DotDot
						value = ".."
						raw = ".."
					end
				else
					newIndex = i + 1
					kind = T.Dot
					value = "."
					raw = "."
				end
			elseif action == 5 then -- [ or long string
				local nb = bytes[i + 1]
				if nb == 91 or nb == 61 then
					local level = openLongBracket(source, i, length)
					if level then
						local sIndex, sValue, sRaw, sErr = scanString(source, i, length, bytes)
						newIndex = sIndex
						kind = T.String
						value = sValue
						raw = sRaw
						errorMsg = sErr
						quoteStyle = "long"
						blockDepth = level
						multiline = true
					else
						newIndex = i + 1
						kind = T.LBracket
						raw = "["
					end
				else
					newIndex = i + 1
					kind = T.LBracket
					raw = "["
				end
			elseif action == 6 then -- / or // or /= or //=
				local nb = bytes[i + 1]
				if nb == 47 then
					if bytes[i + 2] == 61 then
						newIndex = i + 3
						kind = T.DoubleSlashEq
						value = "//="
						raw = "//="
					else
						newIndex = i + 2
						kind = T.DoubleSlash
						value = "//"
						raw = "//"
					end
				elseif nb == 61 then
					newIndex = i + 2
					kind = T.SlashEq
					value = "/="
					raw = "/="
				else
					newIndex = i + 1
					kind = T.Slash
					value = "/"
					raw = "/"
				end
			elseif action == 7 then -- backtick
				local chunkIndex, chunk, rawChunk, terminator, err =
					scanInterpolatedChunk(source, i + 1, length, bytes)
				newIndex = chunkIndex
				errorMsg = err
				value = chunk
				raw = rawChunk
				multiline = true
				if terminator == "{" then
					kind = T.InterpBegin
					interpDepth += 1
					if not interpStack then
						interpStack = {}
					end
					(interpStack :: { { braceDepth: number } })[interpDepth] = { braceDepth = 0 }
				else
					kind = T.InterpSimple
				end
			elseif action == 8 then
				local newPos, codepoint = decodeUnicode(source, i, length)
				newIndex = newPos
				if codepoint then
					local confusable = confusables[codepoint]
					errorMsg = format("Unicode character U+%x", codepoint)
					errorHint = if confusable then `did you mean '{confusable}'?` else nil
				else
					errorMsg = "invalid UTF-8 sequence"
				end
			end

			index = newIndex
			local endLine: number
			local endColumn: number
			if multiline then
				endLine, endColumn = advanceRange(bytes, startIndex, index, beginLine, beginColumn)
			else
				endLine = beginLine
				endColumn = beginColumn + (index - startIndex)
			end
			line = endLine
			column = endColumn
			if errorMsg then
				addError(errors, errorMsg, errorHint, beginLine, beginColumn, endLine, endColumn)
			end
			if kind then
				local token: Types.Token = {
					kind = kind,
					startIndex = startIndex,
					endIndex = index - 1,
					line = beginLine,
					column = beginColumn,
					endLine = endLine,
					endColumn = endColumn,
					value = value,
					raw = raw,
				}
				if isNumber then
					token.parseResult = parseResult
					token.isInteger = isInteger
					token.low = low
					token.high = high
				end
				if quoteStyle then
					token.quoteStyle = quoteStyle
					token.blockDepth = blockDepth
				end
				tokenCount += 1
				tokens[tokenCount] = token
			end
		end
	end

	return tokens, comments, errors
end

return Lexer
