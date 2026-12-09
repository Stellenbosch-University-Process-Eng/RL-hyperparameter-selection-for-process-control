function SIG = initialize_h_net(PS_states,param)

    %% parameters for tanh output layer activation (2023-06-02)
    tanhPar.a = 1;              % absolute value of maximum and minimum of tanh activation function
    tanhPar.c = 2;              % "steepness" of tanh activation function

    %% Define sigmoid section of actor network 
    % RBF specifications
    min_error = -1;
    min_I = -1;
    max_error = 1;
    max_I = 1;
    
    % width specification
    uniform_RBF_width = 2;%10;
    
    SIG.NN.k_output = 1;              % number of neurons in the output layer
    SIG.NN.alpha = 1e-5;              % step size for network training
    SIG.NN.L = 2;                     % number of layers (excluding the input layer)
    SIG.NN.linearActM = 1;
    SIG.NN.activation_type = 1;
    
    SIG.NN.dont_adjust_output_bias = 0; % set equal to one if output layer bias must remain constant (2023-06-01)
    SIG.NN.linearRBF = 0; % set equal to one if only heights of RBFs must be adjusted (2023-06-02)
    
    % create a regular grid
    sqr_root_of_num_hidden = 4; % square root of the number of hidden nodes 
    SIG.NN.k_hidden = sqr_root_of_num_hidden^2; % number of hidden nodes
    SIG.NN.hidden_layer_parameters = zeros(3,(sqr_root_of_num_hidden)^2); % matrix containing hidden layer parameters 
    error_dim = linspace(min_error,max_error,sqr_root_of_num_hidden); % number of error coordinates 
    int_error_dim = linspace(min_I,max_I,sqr_root_of_num_hidden); % number of integral error coordinates 
    [ERR,intERR] = ndgrid(error_dim,int_error_dim); % create a grid of basis function locations 
    aa = reshape(ERR,1,( sqr_root_of_num_hidden )^2); % change error coordinates to a row vector 
    bb = reshape(intERR,1,( sqr_root_of_num_hidden )^2); % change integral error coordinates to a row vector 
    SIG.NN.hidden_layer_parameters(1,:) = uniform_RBF_width*ones(1,sqr_root_of_num_hidden^2); % populate initial width parameters 
    SIG.NN.hidden_layer_parameters(2,:) = aa; % populate initial centre locations for error 
    SIG.NN.hidden_layer_parameters(3,:) = bb; % populate initial centre locations for integral error 
    
    % initialize all parameters of the output layer
    SIG.NN.output_layer_parameters = [0;1.5*ones(SIG.NN.k_hidden,1)]; % initialize output layer parameters


    SIG.NN.k_hidden_warm = SIG.NN.k_hidden;

    %% visualise
    % lower- and upper bound of unscaled states
    L_S1 = -1;
    L_S2 = -100;
    L_S3 = -10;
    H_S1 = 1;
    H_S2 = 100;
    H_S3 = 10;
    
    resolution = 100; % resolution used for visualisations
    
    ss1 = linspace(L_S1,H_S1,resolution);       % range for E
    ss2 = linspace(L_S2,H_S2,resolution);       % range for I
    ss3 = linspace(L_S3,H_S3,resolution);       % range for D
    [SS1,SS2,SS3] = ndgrid(ss1,ss2,ss3);
    for outer = 1:1:size(SS1,1)
        for inner = 1:1:size(SS2,1)
            % scale states
            [InputsScaled,~] = mapminmax('apply',[SS1(outer,inner),SS2(outer,inner),SS3(outer,inner)]',PS_states); 
    
            % evaluate soft active region
            h(outer,inner) = evaluate_soft_active_region(SIG.NN,param,InputsScaled(1),InputsScaled(2),tanhPar);
           
        end
    end

    %% plot
    figure
    % create grid of scaled states over which to visualise the policy sections
    [InputsScaled_L,~] = mapminmax('apply',[L_S1,L_S2,L_S3]',PS_states); % scale lower- and upper S1 bounds
    [InputsScaled_H,~] = mapminmax('apply',[H_S1,H_S2,H_S3]',PS_states); % scale lower- and upper S2 bounds
    
    ssc_1 = linspace(InputsScaled_L(1),InputsScaled_H(1),size(ss1,2));
    ssc_2 = linspace(InputsScaled_L(2),InputsScaled_H(2),size(ss2,2));
    [SSC_1,SSC_2] = meshgrid(ssc_1,ssc_2);
    
    msh_1 = mesh(SSC_1,SSC_2,h(:,:)); 
    msh_1.EdgeColor = 'k';
    
    hold on;
    grid on;
    set(gca,'GridAlpha',0.8);
    
    xlabel("E^' (-)"); ylabel("I^' (-)");
    zlabel('h (-)');
    set(gca,'fontsize',15);
    set(gcf,'Color','white'); 

    ax = gca;
    ax.Color = 'w';
    % Gridlines black
    ax.XGrid = 'on';
    ax.YGrid = 'on';
    ax.ZGrid = 'on';
    ax.GridColor = [0 0 0];
    ax.GridAlpha = 1.0;      % Fully opaque gridlines
    
    % Axis labels, tick labels, and title formatting
    ax.FontName = 'Times New Roman';
    ax.FontSize = 12;
    ax.XColor = 'k';
    ax.YColor = 'k';
    ax.ZColor = 'k';

end