import "../../output/init.mjs";

const result = (await abap.Classes.ZCL_LLM_OFFSTACK.run()).get();
const numbers = table => table.array().map(value => value.getRaw());
console.log(JSON.stringify({
  fixture: "tiny-transformer-block",
  first: numbers(result.first),
  second: numbers(result.second),
  cache_entries: result.cache_entries.get(),
}, null, 2));
