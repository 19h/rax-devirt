//! Only a Mac can give a program for macOS access to itself.

use crate::capture::{CaptureError, End, Launch};
use rax::user::console::CapturedConsole;
use rax::user::darwin::loader::ImageFile;
use rax::user::darwin::{DarwinConfig, ExitStatus};
use std::path::Path;

/// There is none.
pub(super) enum Session {}

impl Session {
    pub(super) fn start(
        _program: &Path,
        _bytes: Vec<u8>,
        _launch: &Launch,
    ) -> Result<(Session, DarwinConfig, ImageFile), CaptureError> {
        Err(CaptureError::Start("this computer is no Mac".into()))
    }

    pub(super) fn is_child(&self) -> bool {
        match *self {}
    }

    pub(super) fn enter_child(&mut self) {
        match *self {}
    }

    pub(super) fn pass_on(&self, _console: &CapturedConsole) -> Result<(), CaptureError> {
        match *self {}
    }

    pub(super) fn end(&self, _status: String) -> Result<End, CaptureError> {
        match *self {}
    }

    pub(super) fn exit_like(_status: Result<ExitStatus, CaptureError>) -> ! {
        unreachable!("no program is started")
    }
}
