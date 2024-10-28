%% Code used to fit a neural network to a PID control policy.
%% Name: Edward Bras
%% Date: 2024-08-04
clc;clear;close all;

rng(1)

%% generate training data
% model parameters and controller tuning
param.phi_4 = 0.5; % set dimensionless lead time constant
target_phi = [0.5,0.5]; % target values for phi_1 (fraction dead time) and phi_2 (fraction tau_1)

param.K_2 = 1;

x0 = [0.5,0.5,0.5]; % initial guesses for the dead time, tau_1, and tau_2
[param.dead_time_applied,param.tau_1,param.tau_2,~,param.K_1,phi] = initialise_parallel_processes_model(x0,param.phi_4,target_phi);

param.Kp = ( param.K_1*param.tau_2 + param.K_2*param.tau_1 + param.K_1*(param.tau_1 - param.tau_2) )/param.tau_1;
param.tau_z = param.tau_1*( param.K_1*param.tau_2 + param.K_2*param.tau_1 )/( param.K_1*param.tau_2 + param.K_2*param.tau_1 + param.K_1*(param.tau_1 - param.tau_2) );

param.tau_c = 1; % desired closed-loop time constant

param.char_time = param.dead_time_applied + param.tau_1 + param.tau_2 - param.tau_z;

param.tau_z_dimless = param.tau_z/param.char_time;
param.zero_location = -1/param.tau_z_dimless;

param.Dimless_dead_time = param.dead_time_applied/param.char_time;
param.Dimless_tau_1 = param.tau_1/param.char_time;
param.Dimless_tau_2 = param.tau_2/param.char_time;

param.scale_Kp = 1/param.Kp; % ensures that overall process gain is equal to one

param.Kc = ( param.Dimless_tau_1 + param.Dimless_tau_2 - param.tau_z_dimless )/( param.tau_c + param.Dimless_dead_time );
param.TI = param.Dimless_tau_1 + param.Dimless_tau_2 - param.tau_z_dimless;
param.Td = ( param.Dimless_tau_1*param.Dimless_tau_2 - (param.Dimless_tau_1 + param.Dimless_tau_2 - param.tau_z_dimless)*param.tau_z_dimless )/( param.Dimless_tau_1 + param.Dimless_tau_2 - param.tau_z_dimless );
param.PID_bias = 0;

%% generate training data
PID = @(e,i,d) param.Kc*( e + (1/param.TI)*i - param.Td*d) + param.PID_bias; % PID control equation

% create grid over which to evaluate the PI control policy
sqrt_of_resolution = 15;
ee = linspace(-1,1,sqrt_of_resolution);              % error 
ii = linspace(-100,100,sqrt_of_resolution);          % integral error
dd = linspace(-10,10,sqrt_of_resolution);            % derivative of CV
[E,I,D] = ndgrid(ee,ii,dd);  % grid over which to evaluate PI policy

PID_eval = PID(E,I,D);

% reshape input and target matrices
data.P_mat(1,:) = reshape(E,1,size(E,1)*size(E,2)*size(E,3));
data.P_mat(2,:) = reshape(I,1,size(I,1)*size(I,2)*size(I,3));
data.P_mat(3,:) = reshape(D,1,size(D,1)*size(D,2)*size(D,3));
data.T_mat = reshape(PID_eval,1,size(PID_eval,1)*size(PID_eval,2)*size(PID_eval,3));

%% data processing before neural network training
[~,PS_states] = mapminmax(data.P_mat,-1,1);      % scale network inputs
[~,PS_actions] = mapminmax(data.T_mat,-1,1);    % scale targets

%% create a feedforward network
numHidden = 15;
net = feedforwardnet(numHidden); % create feedforward NN

net.layers{1}.transferFcn = 'poslin'; %'logsig'; % set hidden layer activation
net.layers{2}.transferFcn = 'tansig'; % set output layer activation

net.inputs{1}.processFcns = {'removeconstantrows','mapminmax'}; % specify processing functions for input one

net.layers{1}.initFcn = 'initnw'; % specify weight initialization algorithm
net.layers{2}.initFcn = 'initnw'; % specify weight initialization algorithm

%% specify initialization method, performance function, and training algorithm
net.initFcn = 'initlay'; % used specified layer-to-layer initialization
net.performFcn = 'mse';
net.trainFcn = 'trainlm'; 

net = configure(net,data.P_mat,data.T_mat); % configure network specifications for the data set

%% specify what training information must be displayed 
net.plotFcns = {'plotperform','plottrainstate'}; % plot performance on 

%% initialize and train NN
net = init(net);
net.trainParam.epochs = 1500;%5000;
% net.trainParam.goal = 0.02; 
% net.trainParam.max_fail = 1e6;
[net,tr] = train(net,data.P_mat,data.T_mat);

%% simulate the trained NN
Y_predictions = sim(net,data.P_mat); 

%% extract the weights and biases of the trained neural network
NN.hidden_layer_parameters(1,:) = net.b{1}';
A = net.IW{1}';
NN.hidden_layer_parameters = [NN.hidden_layer_parameters;A];

%%
NN.output_layer_parameters(1,:) = net.b{2};
B = net.LW{2}';
NN.output_layer_parameters = [NN.output_layer_parameters;B];
% NN.output_layer_parameters(2:(numHidden+1),1) = net.LW{2}';

NN.L = 2; % number of layers after the input layer
NN.k_hidden = numHidden;
NN.a = 1; % set the shape parameter of the sigmoid function equal to one (corresponds with its use in the built-in function)
NN.k_output = 1; % number of output nodes

%% plot linear regressions for training, validation, and testing data
figure
Outputs = net(data.P_mat);
trOut = Outputs(tr.trainInd);
valOut = Outputs(tr.valInd);
testingOut = Outputs(tr.testInd);
trTargets = data.T_mat(tr.trainInd);
valTargets = data.T_mat(tr.valInd);
testingTargets = data.T_mat(tr.testInd);

plotregression(trTargets,trOut,'Train',valTargets,valOut,'Validation',testingTargets,testingOut,'Testing');

subplot(2,2,1)
set(gca,'FontSize',15);
subplot(2,2,2)
set(gca,'FontSize',15);
subplot(2,2,3)
set(gca,'FontSize',15);

set(gcf,'Color','w');

% %% visualize the analytical PI control policy and the warm-started policy
% figure
% a = mesh(E,I,PID_eval); hold on;
% b = mesh(E,I,reshape(net(data.P_mat),sqrt_of_resolution,sqrt_of_resolution));
% lgnd = legend('analytical','NN');
% 
% % formatting
% a.EdgeColor = 'k';
% a.FaceColor = 'k';
% a.FaceAlpha = 0.5;
% 
% b.EdgeColor = 'b';
% b.FaceColor = 'g';
% b.FaceAlpha = 1;
% b.LineWidth = 3;
% 
% set(gca,'gridAlpha',0.8,'FontSize',15); set(gcf,'Color','w');
% xlabel("E^' (kmol/m^3)"); ylabel("I^' (kmol x min/m^3)"); zlabel("F_c^' (m^3/min)");