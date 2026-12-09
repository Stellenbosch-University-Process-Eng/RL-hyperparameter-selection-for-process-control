% function used to initialize critic parameters 
function critic = createCriticFromScratch(c_L,c_H,critAlpha)
    % Initialize RBFNN critic 
    critic.NN.k_output = 1;                     % number of neurons in the output layer
    critic.NN.alpha = critAlpha; %0.5;%1e-5;                % step size for network training
    critic.NN.L = 2;                            % number of layers (excluding the input layer)
    critic.NN.linearActM = 1;
    critic.NN.activation_type = 1;
    
    critic.NN.dont_adjust_output_bias = 0; % set equal to one if output layer bias must remain constant 
    critic.NN.linearRBF = 0; % set equal to one if only heights of RBFs must be adjusted 
    
    cube_root_of_num_hidden = 4; % root of the number of hidden nodes 
    critic.NN.k_hidden = cube_root_of_num_hidden^3; % number of hidden nodes
    critic.NN.hidden_layer_parameters = zeros(3,(cube_root_of_num_hidden)^3); % matrix containing hidden layer parameters 
    error_dim = linspace(c_L,c_H,cube_root_of_num_hidden); % number of error coordinates 
    int_error_dim = linspace(c_L,c_H,cube_root_of_num_hidden); % number of integral error coordinates 
    CV_deriv_dim = linspace(c_L,c_H,cube_root_of_num_hidden); % number of CV derivative coordinates
    [ERR,intERR,CVDER] = ndgrid(error_dim,int_error_dim,CV_deriv_dim); % create a grid of basis function locations 
    aa = reshape(ERR,1,( cube_root_of_num_hidden )^3); % change error coordinates to a row vector 
    bb = reshape(intERR,1,( cube_root_of_num_hidden )^3); % change integral error coordinates to a row vector 
    cc = reshape(CVDER,1,( cube_root_of_num_hidden )^3);  % change dCV/dt coordinates to a row vector
    critic.NN.hidden_layer_parameters(1,:) = 20*ones(1,cube_root_of_num_hidden^3); 
    critic.NN.hidden_layer_parameters(2,:) = aa; % populate initial centre locations for error 
    critic.NN.hidden_layer_parameters(3,:) = bb; % populate initial centre locations for integral error 
    critic.NN.hidden_layer_parameters(4,:) = cc; % populate initial centre locations for derivative of CV
    
    % initialize all parameters of the output layer
    critic.NN.output_layer_parameters = 0.01*rand(( critic.NN.k_hidden+1 ),1);

end