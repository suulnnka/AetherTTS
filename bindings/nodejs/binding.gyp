{
  "targets": [
    {
      "target_name": "aethertts_node",
      "sources": ["src/addon.c"],
      "include_dirs": ["../../cpp/include"],
      "conditions": [
        [
          "OS=='linux'",
          {
            "libraries": [
              "-L<(module_root_dir)/../../cpp/build",
              "-laethertts_c_api",
              "-Wl,-rpath,<(module_root_dir)/../../cpp/build"
            ]
          }
        ],
        [
          "OS=='mac'",
          {
            "libraries": [
              "-L<(module_root_dir)/../../cpp/build",
              "-laethertts_c_api",
              "-Wl,-rpath,<(module_root_dir)/../../cpp/build"
            ]
          }
        ],
        [
          "OS=='win'",
          {
            "libraries": [
              "<(module_root_dir)/../../cpp/build/Release/aethertts_c_api.lib"
            ]
          }
        ]
      ]
    }
  ]
}
