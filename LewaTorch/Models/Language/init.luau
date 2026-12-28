--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Models.Language.init  (aggregate)
--
-- Full-network constructors for sequence/language modeling.
--////////////////////////////////////////////////////////////////////

local NanoGPT = require(script.Parent.NanoGPT)
local Bert = require(script.Parent.Bert)
local LstmLm = require(script.Parent.LstmLm)

local Language = {
    NanoGPT = NanoGPT,
    Bert = Bert,
    LstmLm = LstmLm,
}

return Language
