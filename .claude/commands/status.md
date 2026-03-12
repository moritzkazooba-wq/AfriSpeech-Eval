Project status:
1. List src/afrispeech_eval/ modules: "implemented" or "stub"
2. Count tests by marker (unit/integration/gpu)
3. grep -rn "async def" src/ — list hits (should only be in api/)
4. grep -rn "TODO\|FIXME" src/ — list remaining
5. Summary: X/Y modules, Z tests, async boundary clean (yes/no)