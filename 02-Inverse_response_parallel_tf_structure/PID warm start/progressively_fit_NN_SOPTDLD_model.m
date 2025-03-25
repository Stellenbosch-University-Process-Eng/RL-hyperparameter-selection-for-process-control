%% Code used to fit a neural network to a PID control policy.
%% Name: Edward Bras
%% Date: 2024-08-04
clc;clear;close all;

rng(1)

%% generate training data
% define model parameters
param.t_63 = 1;    % t63 time used to scale the speed of process response
param.K_2 = 1;     % gain of parallel process 2

param.phi_0 = 0;   % set fraction dead time
param.phi_1 = 0.1; % fraction time constant one

param.phi_3 = -0.6; % set fraction lead time constant

param.phi_2 = param.t_63 - param.phi_0 - param.phi_1 + param.phi_3; % calculate fraction time constant two

param.zero_location = -1/param.phi_3; % location of zero in overall transfer function

param.K_1 = (param.K_2*param.phi_1 - param.phi_3*param.K_2)/(param.phi_3-param.phi_2); % gain of parallel process 1

param.Kp = param.K_1 + param.K_2; % overall process gain

param.scale_Kp = 1/param.Kp;

%% PID controller tuning parameters
% IMC PID tuning parameters
param.tau_c = 1; % desired closed-loop time constant
param.Kp_scaled = param.Kp*param.scale_Kp; % scaled gain

param.Kc = 0.1;  %(1/param.Kp_scaled)*(param.phi_1 + param.phi_2 - param.phi_3)/(param.tau_c + param.phi_0);
param.TI = 0.15; %param.phi_1 + param.phi_2 - param.phi_3;
param.Td = ( param.phi_1*param.phi_2 - (param.phi_1 + param.phi_2 - param.phi_3)*param.phi_3 )/( param.phi_1 + param.phi_2 - param.phi_3 );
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
net.trainFcn = 'trainbr'; 

net = configure(net,data.P_mat,data.T_mat); % configure network specifications for the data set

%% specify what training information must be displayed 
net.plotFcns = {'plotperform','plottrainstate'}; % plot performance on 

%% initialize and train NN
net = init(net);

NN.logging.theta_warm_initial = "tauc_changed_progr_phi3_min05_net.mat";
oldnet = load(NN.logging.theta_warm_initial);
oldnet = oldnet.net;
net.b{1} = oldnet.b{1};
net.IW{1} = oldnet.IW{1};
net.b{2} = oldnet.b{2};
net.LW{2} = oldnet.LW{2};

net.trainParam.epochs = 3000;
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

%% parameter logging
NN.logging.phi_0_entered = sprintf('phi_0 = %.1f', param.phi_0);
NN.logging.phi_1_entered = sprintf('phi_1 = %.1f', param.phi_1);
NN.logging.phi_3_entered = sprintf('phi_3 = %.1f', param.phi_3);