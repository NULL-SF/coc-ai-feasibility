"""Malformed forwarded method + HTML responses + safe pre-dispatch retry."""
import asyncio,json,socket,threading
from functools import partial
from http.server import ThreadingHTTPServer
from engine_runtime import ROOT
from serve_original_battle import Handler
from playwright.async_api import async_playwright

async def main():
 class Probe(Handler):
  dispatched=0
  def do_POST(self):
   type(self).dispatched+=1
   self.rfile.read(int(self.headers.get('Content-Length','0')))
   self.respond(200,{'dispatched':True})
 server=ThreadingHTTPServer(('127.0.0.1',0),partial(Probe,directory=str(ROOT/'visualization')))
 threading.Thread(target=server.serve_forever,daemon=True).start()
 try:
  def wire_request(prefix):
   with socket.create_connection(server.server_address) as client:
    client.sendall(prefix+b'POST /api/create HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}')
    chunks=[]
    while chunk:=client.recv(65536):chunks.append(chunk)
   head,body=b''.join(chunks).split(b'\r\n\r\n',1)
   return head,json.loads(body)
  for prefix in (b'',b'\x09'+b'\x00'*12):
   before=Probe.dispatched;head,value=wire_request(prefix)
   assert b'200' in head and value['dispatched'] and Probe.dispatched==before+1
  before=Probe.dispatched;head,value=wire_request(b'\x09'+b'\x00'*11)
  assert value['pre_dispatch'] and value['code']=='invalid_http_request'
  assert b'501' in head and b'Connection: close' in head and b'application/json' in head
  assert Probe.dispatched==before
  async with async_playwright() as p:
   browser=await p.chromium.launch(headless=True,args=['--no-sandbox']);page=await browser.new_page()
   await page.goto('http://127.0.0.1:'+str(server.server_port)+'/editor.html')
   await page.add_script_tag(content=(ROOT/'frontend/api-client.js').read_text())
   report=await page.evaluate('''async()=>{
    const original=window.fetch;let n=0;const result={};
    try{
     window.fetch=async()=>{n++;return new Response('<!DOCTYPE html><title>bad gateway</title>',{status:502,headers:{'Content-Type':'text/html'}})};
     try{await requestAPI('create',{});throw Error('HTML accepted')}catch(e){if(e instanceof SyntaxError||!e.message.includes('/api/create')||!e.message.includes('502'))throw e;}
     if(n!==1)throw Error('Ambiguous POST replayed');result.html_post_not_replayed=true;
     n=0;window.fetch=async()=>{n++;return new Response(JSON.stringify(n===1?{code:'invalid_http_request',pre_dispatch:true,error:'bad method'}:{ok:true}),{status:n===1?501:200})};
     if(!(await requestAPI('create',{})).ok||n!==2)throw Error('Pre-dispatch retry failed');result.rejected_request_retried_once=true;
     n=0;window.fetch=async()=>{n++;return new Response(JSON.stringify({error:'native rejected'}),{status:400})};
     try{await requestAPI('touch',{});throw Error('Business failure accepted')}catch(e){if(e.message!=='native rejected')throw e;}
     if(n!==1)throw Error('Business command replayed');result.business_errors_not_replayed=true;
     n=0;window.fetch=async()=>{n++;return new Response(JSON.stringify({code:'invalid_http_request',pre_dispatch:true,error:'still rejected'}),{status:501})};
     try{await requestAPI('create',{});throw Error('Repeated failure accepted')}catch(e){if(e.message!=='still rejected')throw e;}
     if(n!==2)throw Error('Unbounded retries');result.retry_bounded=true;
     return result;
    }finally{window.fetch=original;}
   }''')
   await browser.close()
  result={'passed':True,'unknown_prefix_rejected_as_json':True,'unknown_prefix_not_dispatched':True,'known_forwarding_prefix_dispatched_once':True,'connection_closed':True,**report}
  (ROOT/'android-runtime/http-boundary-verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
 finally:server.shutdown();server.server_close()

if __name__=='__main__':asyncio.run(main())
