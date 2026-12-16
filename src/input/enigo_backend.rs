use anyhow::{anyhow, Result};
use enigo::{Button, Coordinate, Direction, Enigo, Mouse, Settings};

use super::{PointerAction, PointerBackend};

pub struct EnigoBackend {
    enigo: Enigo,
    left_held: bool,
}

impl EnigoBackend {
    pub fn new() -> Result<Self> {
        let enigo = Enigo::new(&Settings::default())
            .map_err(|e| anyhow!("failed to initialize enigo mouse backend: {e}"))?;
        Ok(Self {
            enigo,
            left_held: false,
        })
    }
}

impl PointerBackend for EnigoBackend {
    fn screen_size(&self) -> Result<(i32, i32)> {
        self.enigo
            .main_display()
            .map_err(|e| anyhow!("failed to query primary display size: {e}"))
    }

    fn apply(&mut self, action: PointerAction) -> Result<()> {
        match action {
            PointerAction::MoveAbs { x, y } => {
                self.enigo
                    .move_mouse(x, y, Coordinate::Abs)
                    .map_err(|e| anyhow!("move_mouse failed: {e}"))?;
            }
            PointerAction::LeftDown => {
                if !self.left_held {
                    self.enigo
                        .button(Button::Left, Direction::Press)
                        .map_err(|e| anyhow!("left button press failed: {e}"))?;
                    self.left_held = true;
                }
            }
            PointerAction::LeftUp => {
                if self.left_held {
                    self.enigo
                        .button(Button::Left, Direction::Release)
                        .map_err(|e| anyhow!("left button release failed: {e}"))?;
                    self.left_held = false;
                }
            }
            PointerAction::RightClick => {
                self.enigo
                    .button(Button::Right, Direction::Click)
                    .map_err(|e| anyhow!("right button click failed: {e}"))?;
            }
        }
        Ok(())
    }

    fn release_all(&mut self) -> Result<()> {
        if self.left_held {
            self.apply(PointerAction::LeftUp)?;
        }
        Ok(())
    }

    fn is_left_held(&self) -> bool {
        self.left_held
    }
}

impl Drop for EnigoBackend {
    fn drop(&mut self) {
        let _ = self.release_all();
    }
}
