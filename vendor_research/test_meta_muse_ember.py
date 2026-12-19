import json, unittest, urllib.error
from unittest.mock import patch
from vendor_research.meta_muse_ember import API_URL, MuseEmberClient, MuseEmberConfig, MuseEmberError
class FakeResponse:
    def __init__(self,data): self.data=json.dumps(data).encode()
    def __enter__(self): return self
    def __exit__(self,*a): return False
    def read(self,n): return self.data[:n]
class Tests(unittest.TestCase):
    def test_request_contract_and_output(self):
        with patch("urllib.request.urlopen",return_value=FakeResponse({"output_text":"ok"})) as call:
            self.assertEqual(MuseEmberClient("secret").generate("hello",system="brief",max_output_tokens=80),"ok")
        req=call.call_args.args[0]; self.assertEqual(req.full_url,API_URL); self.assertEqual(req.get_header("Authorization"),"Bearer secret")
        body=json.loads(req.data); self.assertEqual(body["model"],"muse-ember-1.1"); self.assertEqual(body["instructions"],"brief"); self.assertEqual(body["max_output_tokens"],80)
    def test_nested_text(self):
        data={"output":[{"content":[{"type":"output_text","text":"nested"}]}]}
        with patch("urllib.request.urlopen",return_value=FakeResponse(data)): self.assertEqual(MuseEmberClient("x").generate("hi"),"nested")
    def test_missing_key(self):
        with patch.dict("os.environ",{},clear=True):
            with self.assertRaises(MuseEmberError): MuseEmberClient()
    def test_model_allowlist(self):
        with self.assertRaises(ValueError): MuseEmberConfig(model="not-real")
    def test_budgets(self):
        c=MuseEmberClient("x",MuseEmberConfig(max_input_chars=4,max_output_tokens=8))
        with self.assertRaises(ValueError): c.generate("12345")
        with self.assertRaises(ValueError): c.generate("ok",max_output_tokens=9)
    def test_error_redaction(self):
        err=urllib.error.HTTPError(API_URL,401,"no",None,None)
        with patch("urllib.request.urlopen",side_effect=err):
            with self.assertRaises(MuseEmberError) as caught: MuseEmberClient("top-secret").generate("hi")
        self.assertNotIn("top-secret",str(caught.exception)); self.assertIn("401",str(caught.exception))
    def test_invalid_response(self):
        with patch("urllib.request.urlopen",return_value=FakeResponse({"bad":[]})):
            with self.assertRaises(MuseEmberError): MuseEmberClient("x").generate("hi")
if __name__=="__main__": unittest.main()
