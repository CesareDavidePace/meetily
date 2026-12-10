// speaker/
//
// Speaker identification: who said each transcript segment, and recognition
// of the same people across meetings through local voice profiles.
//
// - The live pipeline labels every VAD segment with its dominant audio source
//   (microphone = the user, system = remote participants).
// - When the optional voice model is downloaded, each segment also gets a voice
//   embedding that is clustered into speakers and matched against the profiles
//   stored in the local database (speaker_profiles). Nothing leaves the device.

pub mod commands;
pub mod embedder;
pub mod enroll;
pub mod fbank;
pub mod names;
pub mod preferences;
pub mod repository;
pub mod segmenter;
pub mod session;
pub mod tracker;

pub use tracker::Source;
