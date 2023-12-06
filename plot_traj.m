function plot_traj(fn)
if nargin < 1
    fn = '/media/jhuai/docker/bsplines_ws_rel/maplab_tumviroom1_stereo_uniform.txt';
end
d = readmatrix(fn);
close all;
xid = find(abs(d(:, 2)) > 100);
fprintf('warn: abnormal pose at\n');
fprintf('%.5f, ', d(xid, 1));
fprintf('\n');
d(xid, :) = [];

plot3(d(:, 2), d(:, 3), d(:, 4), 'r');
axis equal; grid on;
xlabel('x'); ylabel('y'); zlabel('z');
end
