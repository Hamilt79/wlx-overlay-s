#[cfg(test)]
use glam::Quat;
use glam::{Affine3A, Mat3A, Vec2, Vec3A};
use wlx_common::config::GeneralConfig;

use crate::windowing::manager::OverlayWindowManager;

pub struct SpaceGravityUpdateParams<'a> {
    pub dt: f32,
    pub dragging: bool,
    pub config: &'a GeneralConfig,
    pub floor_height: f32,

    // current playspace offset
    pub current_space_pos: Vec3A,

    pub current_playspace_rot: Mat3A,
}

pub struct SpaceGravity {
    velocity: Vec3A, // local space
    active: bool,
}

pub fn shift_world<OverlayData>(
    overlays: &mut OverlayWindowManager<OverlayData>,
    anchor: &mut Affine3A,
    before: &Affine3A,
    after: &Affine3A,
) {
    let correction = after.inverse() * before;
    *anchor = correction * *anchor;

    overlays.values_mut().for_each(|overlay| {
        let Some(state) = overlay.config.active_state.as_mut() else {
            return;
        };
        state.transform = correction * state.transform;
        overlay.config.dirty = true;
    });
}

pub struct SpaceGravityUpdateResult {
    pub playspace_pos_offset: Vec3A, // position difference compared to the previous update() call
}

impl SpaceGravity {
    pub fn new() -> Self {
        Self {
            velocity: Vec3A::default(),
            active: false,
        }
    }

    pub fn mark_end_drag(
        &mut self,
        config: &GeneralConfig,
        hand_pos_diff: Vec3A,
        space_rot: Mat3A,
        dt: f32,
    ) {
        if config.space_gravity_enabled {
            self.velocity =
                space_rot.inverse() * hand_pos_diff * config.space_gravity_fling_strength / dt;
        } else {
            self.reset();
        }
    }

    pub fn reset(&mut self) {
        self.velocity = Default::default();
        self.active = false;
    }

    pub fn update(&mut self, par: SpaceGravityUpdateParams) -> Option<SpaceGravityUpdateResult> {
        if par.dragging || !par.config.space_gravity_enabled {
            self.active = false;
            return None;
        }

        let mut velocity = self.velocity;
        velocity += Vec3A::new(0.0, par.config.space_gravity_gravity * par.dt, 0.0) /* downwards gravity */;
        velocity.y = velocity.y.min(200.0);
        velocity *= par.config.space_gravity_damping.powf(par.dt * 10.0) /* damping */;

        // local space
        let prev_pos = par.current_playspace_rot.inverse() * par.current_space_pos;
        let mut space_pos = prev_pos;
        space_pos += velocity * par.dt;
        if par.config.space_gravity_floor_enabled {
            space_pos.y = space_pos.y.min(par.floor_height);
        }

        // at floor height or below
        if par.config.space_gravity_floor_enabled && space_pos.y >= par.floor_height {
            // apply ground friction
            velocity *= 1.0 - par.config.space_gravity_ground_friction * par.dt * 10.0;
        }

        self.velocity = velocity;

        let pos_diff = space_pos - prev_pos;
        self.active = velocity.length_squared() > 0.00003;
        if self.active {
            // Space position changed
            return Some(SpaceGravityUpdateResult {
                playspace_pos_offset: par.current_playspace_rot * pos_diff,
            });
        }

        None
    }

    pub const fn is_active(&self) -> bool {
        self.active
    }
}

pub struct SpaceBoostUpdateParams<'a> {
    pub dt: f32,
    pub config: &'a GeneralConfig,
    /// Runtime-reported HMD pose in the game's stage frame.
    pub hmd: Affine3A,
    /// Maps the game's stage frame into the frame containing the offset translation.
    pub stage_offset: Affine3A,
    /// stick deflection: x strafes, y drives forward
    pub stick: Vec2,
}

#[cfg(test)]
mod gravity_tests {
    use super::*;

    fn config(floor_enabled: bool) -> GeneralConfig {
        serde_json::from_value(serde_json::json!({
            "space_gravity_enabled": true,
            "space_gravity_gravity": 0.0,
            "space_gravity_damping": 1.0,
            "space_gravity_fling_strength": 1.0,
            "space_gravity_ground_friction": 0.0,
            "space_gravity_floor_enabled": floor_enabled,
        }))
        .unwrap()
    }

    #[test]
    fn floor_toggle_controls_clamping_and_ground_friction() {
        for floor_enabled in [false, true] {
            let mut config = config(floor_enabled);
            config.space_gravity_ground_friction = 1.0;
            let mut gravity = SpaceGravity::new();
            gravity.mark_end_drag(&config, Vec3A::Y, Mat3A::IDENTITY, 1.0);
            let result = gravity
                .update(SpaceGravityUpdateParams {
                    dt: 0.05,
                    dragging: false,
                    config: &config,
                    floor_height: 0.0,
                    current_space_pos: Vec3A::ZERO,
                    current_playspace_rot: Mat3A::IDENTITY,
                })
                .unwrap();
            let expected = if floor_enabled { 0.0 } else { 0.05 };
            assert!((result.playspace_pos_offset.y - expected).abs() < 1.0e-6);
            let expected_velocity = if floor_enabled { 0.5 } else { 1.0 };
            assert!((gravity.velocity.y - expected_velocity).abs() < 1.0e-6);
        }
    }

    #[test]
    fn gravity_uses_current_stage_rotation_and_position_after_rotation() {
        let mut config = config(true);
        config.space_gravity_gravity = 1.0;
        let rotation = Mat3A::from_quat(Quat::from_euler(glam::EulerRot::YXZ, 0.7, 0.8, -0.6));
        let mut gravity = SpaceGravity::new();
        let current_pos = rotation * Vec3A::new(2.0, -0.01, 3.0);
        let result = gravity
            .update(SpaceGravityUpdateParams {
                dt: 0.5,
                dragging: false,
                config: &config,
                floor_height: 0.0,
                current_space_pos: current_pos,
                current_playspace_rot: rotation,
            })
            .unwrap();
        let after = rotation.inverse() * (current_pos + result.playspace_pos_offset);
        assert!((after - Vec3A::new(2.0, 0.0, 3.0)).length() < 1.0e-5);
    }

    #[test]
    fn fling_velocity_is_converted_to_stage_frame_and_reset_stops_it() {
        let config = config(false);
        let rotation = Mat3A::from_rotation_z(0.8);
        let physical_velocity = Vec3A::new(1.0, -2.0, 3.0);
        let mut gravity = SpaceGravity::new();
        gravity.mark_end_drag(&config, physical_velocity, rotation, 1.0);
        let result = gravity
            .update(SpaceGravityUpdateParams {
                dt: 0.1,
                dragging: false,
                config: &config,
                floor_height: 0.0,
                current_space_pos: Vec3A::ZERO,
                current_playspace_rot: rotation,
            })
            .unwrap();
        assert!((result.playspace_pos_offset - physical_velocity * 0.1).length() < 1.0e-5);
        assert!(gravity.is_active());
        gravity.reset();
        assert!(!gravity.is_active());
        assert_eq!(gravity.velocity, Vec3A::ZERO);
    }
}

/// Analog stick locomotion, toggled on and off by the `space_boost` binding.
///
/// The translation it contributes is tracked separately from the stage offset so that a
/// plain space reset can put it back, while a full reset can throw it away.
pub struct SpaceBoost {
    enabled: bool,
    /// total translation this has contributed to the stage offset
    offset: Vec3A,
}

impl SpaceBoost {
    pub const fn new() -> Self {
        Self {
            enabled: false,
            offset: Vec3A::ZERO,
        }
    }

    pub const fn enabled(&self) -> bool {
        self.enabled
    }

    pub const fn offset(&self) -> Vec3A {
        self.offset
    }

    /// flips the mode and reports the new state
    pub fn toggle(&mut self) -> bool {
        self.enabled = !self.enabled;
        self.enabled
    }

    /// forgets the accumulated translation and hands it back, so the caller can decide
    /// whether to subtract it from the stage offset (snap back) or leave it (stay put)
    pub fn take_offset(&mut self) -> Vec3A {
        let offset = self.offset;
        self.offset = Vec3A::ZERO;
        offset
    }

    /// Returns the translation to add to the stage offset this frame, or None when the
    /// mode is off or the stick is inside the deadzone.
    ///
    /// Note the sign: moving the stage forward carries the world forward with it, so the
    /// user travels the opposite way. The returned delta is already negated for that.
    pub fn update(&mut self, par: &SpaceBoostUpdateParams) -> Option<Vec3A> {
        if !self.enabled {
            return None;
        }

        let deflection = par.stick.length();
        let deadzone = par.config.space_boost_deadzone.clamp(0.0, 0.99);
        if deflection <= deadzone {
            return None;
        }

        // remap past the deadzone so speed ramps from a standstill at its edge rather
        // than jumping straight to a fraction of full speed
        let throttle = ((deflection - deadzone) / (1.0 - deadzone)).clamp(0.0, 1.0);

        // Flatten in the game's stage frame, before applying the playspace rotation.
        // The physical room's horizontal plane can be tilted relative to the game's
        // floor after space rotate, so flattening in the offset frame causes climbing
        // or sinking in-game.
        let forward = par.hmd.transform_vector3a(Vec3A::NEG_Z);
        let forward = Vec3A::new(forward.x, 0.0, forward.z).normalize_or_zero();
        if forward == Vec3A::ZERO {
            // looking straight up or down leaves no usable heading
            return None;
        }
        let right = Vec3A::new(-forward.z, 0.0, forward.x);

        let heading = (right * par.stick.x + forward * par.stick.y).normalize_or_zero();
        if heading == Vec3A::ZERO {
            return None;
        }

        let delta = par.stage_offset.transform_vector3a(heading)
            * (-throttle * par.config.space_boost_speed * par.dt);
        self.offset += delta;
        Some(delta)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn boost_config() -> GeneralConfig {
        serde_json::from_str(r#"{"space_boost_speed":3.0,"space_boost_deadzone":0.1}"#)
            .expect("default config")
    }

    #[test]
    fn stick_movement_stays_on_game_floor_after_space_rotation() {
        let config = boost_config();
        let rotations = [
            Quat::IDENTITY,
            Quat::from_rotation_y(1.2),
            Quat::from_rotation_x(0.8),
            Quat::from_rotation_z(-1.1),
            Quat::from_euler(glam::EulerRot::YXZ, 1.2, 0.8, -0.6),
        ];

        for rotation in rotations {
            for stick in [Vec2::Y, -Vec2::Y, Vec2::X, -Vec2::X, Vec2::ONE.normalize()] {
                let mut boost = SpaceBoost::new();
                boost.toggle();
                let mut stage =
                    Affine3A::from_rotation_translation(rotation, glam::Vec3::new(2.0, 1.0, -3.0));
                // Keep the physical head fixed while the offset changes, as a runtime
                // does. Its reported pose is relative to the offset game stage.
                let physical_hmd = Affine3A::from_rotation_translation(
                    Quat::from_rotation_y(0.3),
                    glam::Vec3::new(0.0, 1.7, 0.0),
                );
                let initial_height = (stage.inverse() * physical_hmd).translation.y;

                for _ in 0..120 {
                    let delta = boost
                        .update(&SpaceBoostUpdateParams {
                            dt: 1.0 / 60.0,
                            config: &config,
                            hmd: stage.inverse() * physical_hmd,
                            stage_offset: stage,
                            stick,
                        })
                        .expect("movement");
                    let game_delta = stage.inverse().transform_vector3a(delta);
                    assert!(game_delta.y.abs() < 1.0e-5, "{rotation:?}: {game_delta:?}");
                    assert!((delta.length() - 0.05).abs() < 1.0e-5);
                    stage.translation += delta;
                }

                let final_height = (stage.inverse() * physical_hmd).translation.y;
                assert!((final_height - initial_height).abs() < 1.0e-4);
            }
        }
    }

    #[test]
    fn stick_heading_ignores_head_pitch_and_preserves_direction() {
        let config = boost_config();
        for pitch in [-1.0, 0.0, 1.0] {
            let mut boost = SpaceBoost::new();
            boost.toggle();
            let stage = Affine3A::from_quat(Quat::from_euler(glam::EulerRot::YXZ, 0.7, -0.8, 0.4));
            for (stick, expected) in [(Vec2::Y, Vec3A::Z), (Vec2::X, Vec3A::NEG_X)] {
                let delta = boost
                    .update(&SpaceBoostUpdateParams {
                        dt: 1.0,
                        config: &config,
                        hmd: Affine3A::from_rotation_x(pitch),
                        stage_offset: stage,
                        stick,
                    })
                    .expect("movement");
                let game_delta = stage.inverse().transform_vector3a(delta);
                assert!((game_delta - expected * 3.0).length() < 1.0e-5);
            }
        }
    }
}
