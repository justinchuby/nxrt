import Foundation
import NXRT
import NXRTText
import Testing

@Test func tokenizerRoundTrip() throws {
  let json = #"{"version":"1.0","model":{"type":"WordLevel","vocab":{"[UNK]":0,"hi\u0000🌍":1},"unk_token":"[UNK]"}}"#
  let tokenizer = try Tokenizer(json: Data(json.utf8))
  #expect(try tokenizer.encode("hi\0🌍") == [1])
  #expect(try tokenizer.decode([1]) == "hi\0🌍")
  #expect(try tokenizer.decode([]) == "")
  #expect(throws: NXRTError.self) { try tokenizer.decode([-1]) }
  #expect(throws: NXRTError.self) { try Tokenizer(json: Data()) }
}
