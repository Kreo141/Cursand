pub mod enigo_backend;

use anyhow::Result;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PointerAction {
    MoveAbs { x: i32, y: i32 },
    LeftDown,
    LeftUp,
    RightClick,
}

pub trait PointerBackend {
    fn screen_size(&self) -> Result<(i32, i32)>;
    fn apply(&mut self, action: PointerAction) -> Result<()>;
    fn release_all(&mut self) -> Result<()>;
    fn is_left_held(&self) -> bool;
}

/// Logs pointer actions without sending OS mouse events.
#[derive(Debug, Default)]
pub struct DryRunBackend {
    left_held: bool,
    pub actions: Vec<PointerAction>,
}

impl DryRunBackend {
    pub fn new() -> Self {
        Self::default()
    }
}

impl PointerBackend for DryRunBackend {
    fn screen_size(&self) -> Result<(i32, i32)> {
        Ok((1920, 1080))
    }

    fn apply(&mut self, action: PointerAction) -> Result<()> {
        match action {
            PointerAction::LeftDown => {
                if self.left_held {
                    return Ok(());
                }
                self.left_held = true;
            }
            PointerAction::LeftUp => {
                if !self.left_held {
                    return Ok(());
                }
                self.left_held = false;
            }
            PointerAction::MoveAbs { .. } | PointerAction::RightClick => {}
        }
        tracing::debug!(?action, "dry-run pointer action");
        self.actions.push(action);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dry_run_tracks_left_button_and_releases_only_when_held() {
        let mut backend = DryRunBackend::new();
        assert!(!backend.is_left_held());

        backend.release_all().unwrap();
        assert!(backend.actions.is_empty());

        backend.apply(PointerAction::LeftDown).unwrap();
        assert!(backend.is_left_held());
        backend.apply(PointerAction::LeftDown).unwrap();
        assert_eq!(backend.actions, vec![PointerAction::LeftDown]);

        backend.release_all().unwrap();
        assert!(!backend.is_left_held());
        assert_eq!(
            backend.actions,
            vec![PointerAction::LeftDown, PointerAction::LeftUp]
        );
    }
}
