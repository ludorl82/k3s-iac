// The mic capturer: an AudioWorklet that copies each block of 128
// samples, at the card's native rate (often 48 kHz), to the page.
// The page brings it down to 16 kHz when sending (OfflineAudioContext).
class CaptureProcessor extends AudioWorkletProcessor {
  process(inputs) {
    const channel = inputs[0] && inputs[0][0];
    if (channel) this.port.postMessage(channel.slice(0));
    return true;
  }
}
registerProcessor("capteur", CaptureProcessor);
