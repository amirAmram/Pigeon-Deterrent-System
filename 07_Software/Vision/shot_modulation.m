%% Water Jet with Quadratic Air Drag - 3D Aiming Solver
% This script aims a water jet (modeled as point-mass parcels) from (x0,y0,z0)
% to a displaced target (x+dx, y+dy, z+dz) under gravity and quadratic air drag.
% It numerically solves for yaw, elevation, and muzzle speed to minimize miss distance.
% Notes:
% - Comments are in English as requested.
% - No droplet breakup/evaporation; effective diameter d_eff represents jet parcels.
% - Optional wind can be enabled; otherwise yaw is set toward target direction.

clear; clc; close all;

%% ===================== Inputs =====================
% Geometry
x0 = 0;   y0 = 0;   z0 = 0;         % nozzle location [m]
x  = 1.870;  y  = 1.672;  z  = 2.580;         % object at t=0 [m]
deltax = 0.34; deltay = -0.15; deltaz = 0.3;  % displacement to hit [m]

% Physics
g = 9.81;                    % gravity [m/s^2], acting in -Z
rho_air   = 1.225;           % air density at sea level [kg/m^3]
rho_water = 998.0;           % water density [kg/m^3]
Cd        = 0.47;            % drag coefficient (spherical-equivalent, high Re)
d_eff     = 0.01;            % effective droplet/jet diameter [m] (e.g., nozzle dia)

% Wind (optional). Set to [0 0 0] for no wind.
v_wind = [0.0, 0.0, 0.0];    % wind velocity vector [m/s] (Ux, Uy, Uz)

% Solver options
use_wind = any(abs(v_wind) > 0);
hit_tolerance = 0.05;        % allowable 3D miss distance to declare a "hit" [m]
max_time_cap  = 8.0;         % maximum integration time cap [s] (will be auto-updated)
verbose = true;

% Target point
p0 = [x0, y0, z0];
pT = [x + deltax, y + deltay, z + deltaz];

%% ===================== Initial guesses =====================
d = pT - p0;
R = hypot(d(1), d(2));       % horizontal range
dh = d(3);                   % height difference
yaw0 = atan2(d(2), d(1));    % initial yaw guess toward the target

% Vacuum-based minimal-speed heuristic for initial guess:
vmin_vac = sqrt(g*(sqrt(R^2 + dh^2) + dh));     % lower bound without drag
theta_los = atan2(dh, R);                        % line-of-sight elevation
theta0 = theta_los + deg2rad(5);                 % slightly above LOS to compensate drag
v0_0   = max(1.1*vmin_vac, 2.0);                 % bump above vacuum to counter drag

% Integration time guess for cap
T_guess = sqrt( max(2*sqrt(R^2 + dh^2)/g, 0.5) );
max_time_cap = max(max_time_cap, 2.0*T_guess + 2.0);

%% ===================== Optimization setup =====================
% Decision vector s:
% If wind off: s = [log(v0), theta] and yaw fixed to yaw0
% If wind on:  s = [log(v0), theta, yaw]
if use_wind
    s0 = [log(v0_0), theta0, yaw0];
else
    s0 = [log(v0_0), theta0];
end

params.g = g;
params.rho_air = rho_air;
params.rho_water = rho_water;
params.Cd = Cd;
params.d_eff = d_eff;
params.k = 3*Cd*rho_air/(4*rho_water*max(d_eff, 1e-6));  % drag constant [1/m]
params.v_wind = v_wind;
params.use_wind = use_wind;
params.max_time = max_time_cap;

% Objective: minimize minimum 3D distance to target along the trajectory.
% Returns scalar miss distance; optionally penalizes exceeding time window.
obj = @(s) objective_miss_distance(s, p0, pT, params);

opts = optimset('Display','iter','TolX',1e-5,'TolFun',1e-4,'MaxIter',200);
[s_opt, fval] = fminsearch(obj, s0, opts);

% Decode solution
if use_wind
    v0_opt   = exp(s_opt(1));
    elev_opt = s_opt(2);
    yaw_opt  = s_opt(3);
else
    v0_opt   = exp(s_opt(1));
    elev_opt = s_opt(2);
    yaw_opt  = yaw0;
end

% Simulate final trajectory
[traj, t, minDistAlong, minIdx] = simulate_trajectory(p0, v0_opt, yaw_opt, elev_opt, pT, params);

%% ===================== Results =====================
if verbose
    fprintf('Target:        (%.3f, %.3f, %.3f)\n', pT(1), pT(2), pT(3));
    fprintf('Solution:\n');
    fprintf('  v0     = %.3f m/s\n', v0_opt);
    fprintf('  yaw    = %.2f deg\n', rad2deg(yaw_opt));
    fprintf('  elev   = %.2f deg\n', rad2deg(elev_opt));
    fprintf('  min d  = %.3f m (minimum distance to target along trajectory)\n', minDistAlong);
    if minDistAlong <= hit_tolerance
        fprintf('  Status: HIT within tolerance (<= %.2f m)\n', hit_tolerance);
    else
        fprintf('  Status: MISS (you may increase v0, adjust d_eff/Cd, or allow wind yaw optimization)\n');
    end
end

%% ===================== Plot =====================
figure; hold on; grid on; axis equal;
plot3(p0(1), p0(2), p0(3), 'bo', 'MarkerSize', 8, 'LineWidth', 2);       % nozzle
plot3(pT(1), pT(2), pT(3), 'rx', 'MarkerSize', 10, 'LineWidth', 2);      % target
plot3(traj(:,1), traj(:,2), traj(:,3), 'b-', 'LineWidth', 1.8);          % trajectory
plot3(traj(minIdx,1), traj(minIdx,2), traj(minIdx,3), 'ko', 'MarkerSize', 6, 'LineWidth', 1.5); % closest point

xlabel('X [m]'); ylabel('Y [m]'); zlabel('Z [m]');
title('3D Water Jet with Quadratic Drag - Aimed Trajectory');
view(35, 25);
legend({'Nozzle','Target','Trajectory','Closest point'}, 'Location','best');

%% ===================== Helper functions =====================
function J = objective_miss_distance(s, p0, pT, params)
    % Decode decision vector and compute minimum distance to target along the path.
    if params.use_wind
        v0   = exp(s(1));
        elev = s(2);
        yaw  = s(3);
    else
        v0   = exp(s(1));
        elev = s(2);
        % yaw fixed toward target direction (computed in caller), but we re-evaluate here:
        d = pT - p0;
        yaw = atan2(d(2), d(1));
    end

    % Simulate trajectory and compute minimal distance to target
    [~, ~, minDist] = simulate_trajectory(p0, v0, yaw, elev, pT, params);

    % Regularization to avoid unbounded speed search (small weight)
    reg = 1e-4 * v0;

    % Objective: miss distance + small regularization on speed
    J = minDist + reg;
end

function [traj, t, minDist, minIdx] = simulate_trajectory(p0, v0, yaw, elev, pT, params)
    % Build initial state
    v_dir = [cos(elev)*cos(yaw), cos(elev)*sin(yaw), sin(elev)];
    v_init = v0 * v_dir;
    s0 = [p0(:); v_init(:)];  % state = [x y z vx vy vz]'

    % ODE options with event to stop if too far or too low
    opts = odeset('RelTol',1e-7,'AbsTol',1e-9,'Events', @(t,s) stop_event(t,s,p0,pT,params));

    % Integrate
    [t, S] = ode45(@(t,s) eom(t,s,params), [0, params.max_time], s0, opts);

    % Extract trajectory
    traj = S(:,1:3);

    % Minimum distance to target
    diffs = traj - pT(:).';
    dists = sqrt(sum(diffs.^2,2));
    [minDist, minIdx] = min(dists);
end

function ds = eom(~, s, params)
    % Equations of motion with quadratic drag and gravity
    x = s(1:3);
    v = s(4:6);

    v_rel = v - params.v_wind(:).';
    speed_rel = norm(v_rel);

    % Drag acceleration: a_drag = -k * |v_rel| * v_rel
    a_drag = -params.k * speed_rel * v_rel;

    a = [0, 0, -params.g] + a_drag;
    ds = [v(:); a(:)];
end

function [value,isterminal,direction] = stop_event(~, s, p0, pT, params)
    % Stop conditions to limit integration when trajectory is obviously done
    pos = s(1:3);
    v   = s(4:6);

    % 1) If too far from both start and target
    far_limit = 2.5 * norm(pT - p0) + 5.0;
    value_far = far_limit - norm(pos - p0);

    % 2) If went sufficiently below both nozzle and target (descending)
    z_floor = min(p0(3), pT(3)) - 2.0;
    value_low = pos(3) - z_floor;

    % 3) Time-based handled by integrator interval; keep event non-terminal for that
    % Combine: stop if value_far <= 0 OR value_low <= 0
    value = min(value_far, value_low);
    isterminal = 1; % terminate if any negative
    direction = -1; % detect decreasing through zero
end
