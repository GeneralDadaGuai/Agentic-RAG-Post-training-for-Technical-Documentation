import unittest
from techrag.tool_handoff_backend import complete_tool_call

class HandoffTests(unittest.TestCase):
    def test_complete_call(self):
        result = complete_tool_call('<tool_call>\n{"name":"search_docs","arguments":{"query":"JSON-RPC"}}\n</tool_call>')
        self.assertEqual(result['tool_calls'][0]['function']['arguments'], {'query':'JSON-RPC'})

    def test_reject_incomplete_invalid_and_final_text(self):
        cases = ['<tool_call>{"name":"search_docs","arguments":{}}',
                 '<tool_call>{broken}</tool_call>',
                 '<tool_call>{"name":"search_docs","arguments":[]}</tool_call>',
                 '{"answer":"mentions </tool_call>","abstain":false,"citations":[]}',
                 '<tool_call>{"name":"x","arguments":{}}</tool_call>' * 2]
        for text in cases:
            with self.subTest(text=text):self.assertIsNone(complete_tool_call(text))

if __name__ == '__main__':unittest.main()
