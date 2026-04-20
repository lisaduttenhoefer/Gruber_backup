% MATLAB Test Script: Damped Oscillation
clc; clear; close all;

% 1. Setup Parameters
t = linspace(0, 10, 1000);   % Time vector from 0 to 10 seconds
lambda = 0.5;                % Damping coefficient
omega = 2 * pi * 0.8;        % Angular frequency (0.8 Hz)

% 2. Calculate Signals
envelope = exp(-lambda * t);          % Exponential decay
signal = envelope .* sin(omega * t);  % Damped sine wave

% 3. Create Visualization
figure('Name', 'MATLAB VS Code Test', 'Color', [1 1 1]);

% Subplot 1: The Damped Signal
subplot(2, 1, 1);
plot(t, signal, 'LineWidth', 2, 'Color', [0 0.4470 0.7410]);
hold on;
plot(t, envelope, '--r', t, -envelope, '--r'); % Show envelope
grid on;
title('Damped Harmonic Motion');
ylabel('Amplitude');
legend('Signal', 'Envelope');

% Subplot 2: Phase Portrait (Velocity vs Position)
velocity = diff(signal) ./ diff(t); % Numerical derivative
subplot(2, 1, 2);
plot(signal(1:end-1), velocity, 'Color', [0.8500 0.3250 0.0980]);
grid on;
title('Phase Space (Trajectory)');
xlabel('Position');
ylabel('Velocity');

fprintf('Test script executed successfully at %s\n', datestr(now));