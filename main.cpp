#include <iostream>
#include <string>
#include <vector>
#include <ranges>
#include <chrono>
#include <fstream>
#include "opencv4/opencv2/opencv.hpp"
#include <omp.h>
#include "percolation.h"
#include <sstream>


enum percolation_method
{
    classic,
    speedup,
    speed_parallel,
    filter_only
};

struct Config {
    // positional arguments
    percolation_method method;
    std::string image_path;

    // optional arguments
    bool help = false;
    bool filter = false;
    float fc_max = 0.25f;
    float radius_max = 20.0f;
    int N = 21;
    int M = 41;
    float ts_roundness_threshold = 0.4f;
    float t1_background_threshold = 0.8f;
    std::string output;
    int threads = 1;
};

void printUsage()
{
    std::cout << "Usage: ./percolation <method> <path> [options] \n\n"
              << "Positional arguments:\n"
              << "  method, STR                   Processing method: classic | speedup | speed_parallel | filter_only.\n"
              << "  image, STR                    Path to the image file.\n\n"
              << "Options:\n"
              << "  --filter, BOOL                Enables the denoise filter (default: false).\n"
              << "  --fc_max, FLOAT               Brightness threshold for pixels (Needs filter enabled, default: 0.25).\n"
              << "  --radius_max, FLOAT           Threshold for roundness of the percolation region (Needs filter enabled, default: 20.0).\n"
              << "  --N <N>, INT                  Starting window size (default: 21).\n"
              << "  --M <M>, INT                  Maximal window size (default: 41).\n"
              << "  --threshold_ts <ts>, FLOAT    Threshold for roundness of the percolation region (default: 0.4).\n"
              << "  --threshold_t1 <t1>, FLOAT    Threshold to determine if pixel is background (default: 0.8).\n"
              << "  --threads <num>, INT          Number of threads (method: speed_parallel, default: 1).\n"
              << "  --output <file>, STR          Output file (default: <image_name>.png)\n";
}

void debug(Config cfg)
{
    std::cout << "method: " << cfg.method << std::endl
              << "image: " << cfg.image_path << std::endl
              << "filter: " << cfg.filter << std::endl
              << "fc_max: " << cfg.fc_max << std::endl
              << "radius_max: " << cfg.radius_max << std::endl
              << "N: " << cfg.N << std::endl
              << "M: " << cfg.M << std::endl
              << "threshold_ts: " << cfg.ts_roundness_threshold << std::endl
              << "threshold_t1: " << cfg.t1_background_threshold << std::endl
              << "threads: " << cfg.threads << std::endl
              << "output: " << cfg.output << std::endl
              << "help: " << cfg.help << std::endl;
}

static inline std::string depthToMacro(int depth) {
    switch (depth) {
        case CV_8U:  return "8U";
        case CV_8S:  return "8S";
        case CV_16U: return "16U";
        case CV_16S: return "16S";
        case CV_32S: return "32S";
        case CV_32F: return "32F";
        case CV_64F: return "64F";
#if defined(CV_16F)
        case CV_16F: return "16F";
#endif
        default:     return "User?"; // unknown/unsupported
    }
}

void printMatrixInfo(const cv::Mat& image)
{
        std::cout << "\t" << image.rows << " " << image.cols << " " << depthToMacro(image.depth()) << " " << image.channels() << std::endl;
}

bool is_valid_input(const std::string& s)
{
    std::istringstream iss(s);
    float f;
    iss >> std::noskipws >> f; // noskipws considers leading whitespace invalid
    // Check the entire string was consumed and if either failbit or badbit is set
    return iss.eof() && !iss.fail();
}

Config parseArgs(int argc, char* argv[])
{
    if (argc < 3)
    {
        throw std::runtime_error("Missing required positional arguments <method> <image>");
    }

    Config cfg;

    std::string method = argv[1];
    if(method == "classic")
    {
        cfg.method = classic;
    }
    else if(method == "speedup")
    {
        cfg.method = speedup;
    }
    else if(method == "speed_parallel")
    {
        cfg.method = speed_parallel;
    }
    else if(method == "filter_only")
    {
        cfg.method = filter_only;
    }
    else
    {
        throw std::runtime_error("Method does not exist. Please choose between classic, speedup and speed_parallel.");
    }

    cfg.image_path = argv[2];

    for(int i = 3; i < argc; ++i)
    {
        std::string arg = argv[i];

        if (arg == "-h")
        {
            printUsage();
            cfg.help = true;
            return cfg;
        }
        else if(arg == "--filter")
        {
            cfg.filter = true;
        }
        else if(arg == "--fc_max")
        {
            if (i + 1 >= argc || !is_valid_input(argv[i + 1]))
            {
                throw std::runtime_error("Missing value after --fc_max");
            }
            cfg.fc_max = std::stof(argv[++i]);
        }
        else if(arg == "--radius_max")
        {
            if (i + 1 >= argc || !is_valid_input(argv[i + 1]))
            {
                throw std::runtime_error("Missing value after --radius_max");
            }
            cfg.radius_max = std::stof(argv[++i]);
        }
        else if(arg == "--N")
        {
            if (i + 1 >= argc || !is_valid_input(argv[i + 1]))
            {
                throw std::runtime_error("Missing value after --N");
            }
            cfg.N = std::stoi(argv[++i]);
        }
        else if(arg == "--M")
        {
            if (i + 1 >= argc || !is_valid_input(argv[i + 1]))
            {
                throw std::runtime_error("Missing value after --M");
            }
            cfg.M = std::stoi(argv[++i]);
        }
        else if(arg == "--threshold_ts")
        {
            if (i + 1 >= argc || !is_valid_input(argv[i + 1]))
            {
                throw std::runtime_error("Missing value after --threshold_ts");
            }
            cfg.ts_roundness_threshold = std::stof(argv[++i]);
        }
        else if(arg == "--threshold_t1")
        {
            if (i + 1 >= argc || !is_valid_input(argv[i + 1]))
            {
                throw std::runtime_error("Missing value after --threshold_t1");
            }
            cfg.t1_background_threshold = std::stof(argv[++i]);
        }
        else if(arg == "--threads")
        {
            if (i + 1 >= argc || !is_valid_input(argv[i + 1]))
            {
                throw std::runtime_error("Missing value after --threads");
            }
            cfg.threads = std::stoi(argv[++i]);
        }
        else if(arg == "--output")
        {
            if (i + 1 >= argc || is_valid_input(argv[i + 1])) // TODO: function
            {
                throw std::runtime_error("Missing value after --output");
            }
            cfg.output = argv[++i];
        }
        else {
            throw std::runtime_error("Unknown option: " + arg);
        }
    }

    return cfg;
}


void unittest_isInVector()
{
    std::vector<cv::Point2i> points;
    points.push_back(cv::Point2i(0,0));
    points.push_back(cv::Point2i(1,1));
    points.push_back(cv::Point2i(2,3));
    points.push_back(cv::Point2i(4,4));

    cv::Point2i testpoint = cv::Point2i(1,1) ;
    std::cout << "Should be in points " << isInVector(testpoint,points) << std::endl;

    testpoint = cv::Point2i(2,1) ;

    std::cout << "Should not be in points " << isInVector(testpoint,points) << std::endl;


}

void unittest_isinWindow()
{
    std::pair<int, int> testpoint = std::make_pair(14,14) ;
    std::pair<int, int> center = std::make_pair(15,15) ;
    int N = 10;
    std::cout << "isInWindow 14,14:  " << isInWindow(testpoint,center,N) << std::endl;
    testpoint = std::make_pair(2,2) ;
    std::cout << "isInWindow 2,2:  " << isInWindow(testpoint,center,N) << std::endl;

}


void unittest_filter()
{
    std::string image_path = "../results/";
    //std::string image_name = "crack_small_128_result_image_08.png";
    std::string image_name = "crack_large_128_result_image.png";

    int dot_position = image_name.find_first_of(".");

    const float fc_max = 0.25f;
    const float radius_max = 20.0f;
    const int M = 41;

    Config cfg;

    std::string image_name_without_extension = image_name;

    if (dot_position != std::string::npos)
    {
        image_name_without_extension = image_name.substr(0,dot_position);
    }

    //auto x = std::views::split(image_name,".").front();


    //cv::Mat image = cv::imread("../data/crack.png");
    cv::Mat image = cv::imread(image_path+image_name);
    cv::Mat gray;

    cv::Mat crack_image = cv::Mat(image.rows,image.cols,CV_8UC1,cv::Scalar(0));
    cv::Mat background_image = cv::Mat(image.rows,image.cols,CV_8UC1,cv::Scalar(0));;

    cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    printMatrixInfo(gray);

    cv::imshow("window",gray);
    cv::waitKey(0);


    auto start = std::chrono::high_resolution_clock::now();
    std::pair<std::map<std::pair<int,int>, float>,  std::map<std::pair<int,int>, float> > result_pixels = percolationFilter(gray,fc_max,radius_max,M);
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    std::cout << "Runtime: " << duration.count() << std::endl;

    std::map<std::pair<int,int>, float> crack_pixels = result_pixels.first;
    std::map<std::pair<int,int>, float> background_pixels = result_pixels.second;

    for(auto it = crack_pixels.begin(); it != crack_pixels.end(); ++it)
    {
        const std::pair<int,int> temp_coords = it->first;
        crack_image.at<uint8_t>(temp_coords.second,temp_coords.first) = 255;
    }

    for(auto it = background_pixels.begin(); it != background_pixels.end(); ++it)
    {
        const std::pair<int,int> temp_coords = it->first;
        background_image.at<uint8_t>(temp_coords.second,temp_coords.first) = 255;
    }

    imwrite(image_path+"background_"+image_name,background_image);
    imwrite(image_path+"crackground_"+image_name,crack_image);
    std::cout << "Wrote to: " << image_path+"background_"+image_name << std::endl;
}


void openmp_test(cv::Mat& image_given)
{
    cv::Mat image = image_given.clone();

    int numthreads = 16;
    int M = 41;

    int debugArray[16] = {0};
    int lines_to_process = (image.rows - 2*M);
    numthreads = lines_to_process / M;

    std::cout << numthreads << std::endl;


    #pragma omp parallel num_threads(numthreads)
    for (int y = 0; y < image.rows; y++)
    {
        const int tid = omp_get_thread_num();
        const int worksize_y = (image.rows - 2*M)  / numthreads;
        const int work_begin_y = M + ((image.rows - 2*M)  / numthreads) * tid;
        const int work_end_y = work_begin_y + worksize_y - M;

        #pragma omp critical
        if (debugArray[tid] == 0)
        {
            std::cout << tid << ". " << work_begin_y << " / " << work_end_y << std::endl;
            debugArray[tid] = 1;
        }

        if (y < work_begin_y || y >= work_end_y)
        {
            continue;
        }

        for (int x = 0 ; x < image.cols; x++)
        {
            image.at<uint8_t>(y,x) = tid*10;
        }
    }

    cv::imwrite("/home/rohezal/openmptest.png",image);
}

void rotateImage(cv::Mat& img)
{
    if(img.rows < img.cols*4)
    {
        cv::rotate(img, img, cv::ROTATE_90_CLOCKWISE);
    }
}

void unrotateImage(cv::Mat& img)
{
    if(img.rows > img.cols*4)
    {
        cv::rotate(img, img, cv::ROTATE_90_COUNTERCLOCKWISE);
    }
}


int main(int argc, char* argv[])
{
    // Argument Parser
    try {
        Config cfg = parseArgs(argc, argv);
        if(cfg.help)
        {
            return 0;
        }

        //Parameters
        float w = 1;
        int skip_threshold = -1;
        std::string skip_string = std::to_string(skip_threshold);

//        debug(cfg);
//        exit(0);
//    unittest_isInVector();
//    unittest_isinWindow();
//    unittest_filter();
//    exit(0);


        //

//        std::string image_path = "../data/";
//        std::string image_name = "crack_small.png";
        std::string image_name = "";
        std::string output_path = cfg.output;
        if (cfg.output == "")
        {
            int dot_position = cfg.image_path.find_first_of(".");

//            image_name = cfg.image_path;

            if (dot_position != std::string::npos)
            {
                image_name = cfg.image_path.substr(0, dot_position);
            }

            output_path = image_name+"_"+skip_string+"_result_image.png";
        }


        //auto x = std::views::split(image_name,".").front();

        //cv::Mat image = cv::imread("../data/crack.png");
        cv::Mat image;
        cv::Mat gray;

    if (cfg.method != filter_only)
    {
        image = cv::imread(cfg.image_path);
        cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
        printMatrixInfo(gray);
        rotateImage(gray);
        printMatrixInfo(gray);
    }

        //cv::resize(gray,gray,cv::Size(gray.cols/2,gray.rows/2));

        /*
        openmp_test(gray);
        exit(0);
        */

        /*
        cv::imshow("image", gray);
        cv::waitKey();
        */
        std::set<std::pair<int,int> > crack_pixels_speedup;
        std::set<std::pair<int,int> > background_pixels_speedup;
        auto start = std::chrono::high_resolution_clock::now();
        cv::Mat percolatedImage;
        if (cfg.method == filter_only)
        {
            percolatedImage = cv::imread(cfg.image_path, cv::IMREAD_UNCHANGED);
            printMatrixInfo(image);
            printMatrixInfo(percolatedImage);


        }
        else
        {
            switch (cfg.method)
            {
                case speedup:
                    percolatedImage = percolationSpeedUpQ(gray,w,cfg.N,cfg.M,cfg.ts_roundness_threshold,cfg.t1_background_threshold, crack_pixels_speedup, background_pixels_speedup);
                    break;
                case speed_parallel:
                    percolatedImage = percolationSpeedUpQParallel(gray,w,cfg.N,cfg.M,cfg.ts_roundness_threshold,cfg.t1_background_threshold, cfg.threads);
                    break;
                default:
                    percolatedImage = percolate(gray,w,cfg.N,cfg.M,skip_threshold);
            }
            unrotateImage(percolatedImage);
        }

        auto end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);


        if(cfg.filter) // TODO: Fix
        {
//            cv::Mat grey;
            cv::Mat crack_image = cv::Mat(percolatedImage.rows,percolatedImage.cols,CV_8UC1,cv::Scalar(0));
            cv::Mat background_image = cv::Mat(percolatedImage.rows,percolatedImage.cols,CV_8UC1,cv::Scalar(0));;
//
//            cv::cvtColor(percolatedImage, grey, cv::COLOR_BGR2GRAY);

            /*
            const float fc_max = 0.25f;
            const float radius_max = 20.0f;
            const int M = 41;

            cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
            printMatrixInfo(gray);
            cv::imshow("window",gray);
            cv::waitKey(0);


            std::pair<std::map<std::pair<int,int>, float>,  std::map<std::pair<int,int>, float> > result_pixels = percolationFilter(gray,fc_max,radius_max,M);
            */

            //cfg.fc_max = 0.4f; slower but works better

            cv::Mat output_image;
            percolatedImage.convertTo(output_image, CV_8U, 255.0);
            std::pair<std::map<std::pair<int,int>, float>,  std::map<std::pair<int,int>, float> > result_pixels = percolationFilter(output_image, cfg.fc_max, cfg.radius_max, cfg.M);

            std::map<std::pair<int,int>, float> crack_pixels = result_pixels.first;
            std::map<std::pair<int,int>, float> background_pixels = result_pixels.second;

            for(auto it = crack_pixels.begin(); it != crack_pixels.end(); ++it)
            {
                const std::pair<int,int> temp_coords = it->first;
                crack_image.at<uint8_t>(temp_coords.second,temp_coords.first) = 255;
            }

            for(auto it = background_pixels.begin(); it != background_pixels.end(); ++it)
            {
                const std::pair<int,int> temp_coords = it->first;
                background_image.at<uint8_t>(temp_coords.second,temp_coords.first) = 255;
            }

            printMatrixInfo(crack_image);


            imwrite(image_name+"_background.png",background_image);
            imwrite(image_name+"_crackground.png",crack_image);
            cv::imshow("Filtered Crack", crack_image);
            cv::waitKey(0);
            cv::imshow("Filtered Background_image", background_image);
            cv::waitKey(0);

        }

        std::cout << "Runtime: " << duration.count() << std::endl;
        std::ofstream outfile ("../results/runtime_"+image_name+"_"+skip_string+".txt");
        outfile << "Runtime: " << duration.count() << std::endl;
        outfile.close();


        cv::Mat output_image;
        percolatedImage.convertTo(output_image, CV_8U, 255.0);
        imwrite(output_path,output_image);
        cv::Mat binary_image;
        cv::threshold(output_image,binary_image,128,255,cv::THRESH_BINARY);
        imwrite("../results/"+image_name+"_"+skip_string+"_method_"+ std::to_string(cfg.method)+"_filter_"+std::to_string(cfg.filter)+"_binary_image.png",binary_image);

        std::cout << "Saved to: " << output_path << std::endl; // TODO: adjust the different methods


        cv::imshow("image", output_image);
        cv::waitKey();


    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n\n";
        printUsage();
        return 1;
    }

    return 0;
}