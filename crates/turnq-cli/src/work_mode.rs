use crate::config::Profile;
use crate::managed_policy::Policy;
use crate::session::{Session, WorkMode};
use std::sync::Arc;

impl WorkMode {
    pub(crate) fn parse(text: &str) -> Result<Self, String> {
        match text {
            "build" => Ok(Self::Build),
            "plan" => Ok(Self::Plan),
            "managed" => Ok(Self::Managed),
            _ => Err("Choose a mode: plan, build or managed.".into()),
        }
    }

    pub(crate) fn load_policy(self, profile: &Profile) -> Result<Option<Arc<Policy>>, String> {
        if self == Self::Managed {
            let policy = Policy::load(profile)?;
            policy.project(profile)?;
            Ok(Some(Arc::new(policy)))
        } else {
            Ok(None)
        }
    }
}

impl Session {
    pub(crate) fn enter_mode(&mut self, mode: WorkMode, profile: &Profile) -> Result<(), String> {
        let policy = mode.load_policy(profile)?;
        if self.mode != mode || mode == WorkMode::Managed {
            self.agent_jobs.clear();
        }
        self.mode = mode;
        self.policy = policy;
        self.tasklist_active |= mode == WorkMode::Plan;
        Ok(())
    }
}
